"""
Phase 2: clean the raw match downloads into tidy Parquet tables.

    python scripts/clean.py              # processes every data/raw/*.ndjson.gz
    python scripts/clean.py --force      # re-process days that are already cleaned
    python scripts/clean.py --files data/sample/matches_sample.ndjson.gz --out data/sample_clean

For each raw file it writes one Parquet file per table under data/clean/<table>/:

    matches        one row per kept match (start time, duration, winner, rank, patch)
    players        one row per player (hero, team, final K/D/A, souls, won)
    purchases      one row per SHOP item bought: when, and how it left the inventory
                   (kept / sold / upgraded into a bigger item)
    abilities      ability unlocks and ability-point upgrades (kept apart from shop items)
    snapshots      per-player stats every 3 minutes (souls, level, damage, ...)
    objectives     towers / walkers / shrines / mid-boss with destroy times

and appends what was dropped and why to data/clean/report_<day>.json.
"""

import argparse
import glob
import gzip
import json
import os
import re
from bisect import bisect_right
from collections import Counter
from datetime import datetime, timezone

import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RAW_DIR = os.path.join(ROOT, "data", "raw")
ASSET_DIR = os.path.join(ROOT, "data", "assets")
CLEAN_DIR = os.path.join(ROOT, "data", "clean")
TABLES = ["matches", "players", "purchases", "abilities", "snapshots", "objectives"]

MIN_DURATION_S = 15 * 60   # shorter games are usually stomps or early surrenders
UPGRADE_WINDOW_S = 1       # component "sold" within 1s of buying the item it builds into

STAT_COLUMNS = [
    "net_worth", "level", "kills", "deaths", "assists", "player_damage",
    "player_damage_taken", "player_healing", "creep_kills", "denies", "ability_points",
    "max_health", "weapon_power", "tech_power", "damage_mitigated", "self_healing",
    "heal_prevented",
]


# ---------------------------------------------------------------- reference data
def load_assets():
    with open(os.path.join(ASSET_DIR, "items.json"), encoding="utf-8") as f:
        items = {i["id"]: i for i in json.load(f)}
    with open(os.path.join(ASSET_DIR, "heroes.json"), encoding="utf-8") as f:
        heroes = {h["id"]: h["name"] for h in json.load(f)}
    with open(os.path.join(ASSET_DIR, "patches.json"), encoding="utf-8") as f:
        posts = json.load(f)
    # Patch notes are often posted days or weeks late (several forum notes were all
    # published on 2026-09-16), so the publish date is unreliable. Use the date in the
    # title ("Minor Update - 11-30-2026", "09-29-2026") when there is one.
    patches = {}
    for p in posts:
        title = p["title"].strip()
        found = re.search(r"(\d{2})-(\d{2})-(\d{4})", title)
        if found:
            mm, dd, yyyy = found.groups()
            day = f"{yyyy}-{mm}-{dd}"
        else:
            day = p["pub_date"][:10]
        patches.setdefault(day, title)
    patches = sorted(patches.items())  # [(YYYY-MM-DD, title)]
    return items, heroes, patches


def to_unix(start_time):
    if isinstance(start_time, (int, float)):
        return int(start_time)
    return int(datetime.strptime(start_time, "%Y-%m-%d %H:%M:%S")
               .replace(tzinfo=timezone.utc).timestamp())


def team_num(t):
    if isinstance(t, str):
        return int(t.replace("Team", ""))
    return int(t)


def patch_for(ts, patches):
    """Most recent patch dated on or before the match's (UTC) start day.

    Patch notes give a day but not a time, so matches played on a patch day may come
    from either side of the patch; `is_patch_day` marks them so they can be dropped.
    """
    day = datetime.fromtimestamp(ts, timezone.utc).strftime("%Y-%m-%d")
    i = bisect_right([p[0] for p in patches], day) - 1
    if i < 0:
        return None, None, False
    return patches[i][0], patches[i][1], patches[i][0] == day


# ---------------------------------------------------------------- filters
def drop_reason(m):
    players = m.get("players") or []
    if len(players) != 12:
        return "not_12_players"
    if m.get("not_scored"):
        return "not_scored"
    if m.get("low_pri_pool"):
        return "low_priority_pool"
    if m.get("new_player_pool"):
        return "new_player_pool"
    if (m.get("duration_s") or 0) < MIN_DURATION_S:
        return "shorter_than_15_min"
    if any((p.get("abandon_match_time_s") or 0) > 0 for p in players):
        return "player_abandoned"
    if any(not p.get("items") for p in players):
        return "missing_item_data"
    if m.get("winning_team") is None:
        return "no_winner"
    return None


# ---------------------------------------------------------------- per-match parsing
def parse_match(m, items, heroes, patches, unknown_items):
    mid = m["match_id"]
    ts = to_unix(m["start_time"])
    winner = team_num(m["winning_team"])
    patch_date, patch_title, is_patch_day = patch_for(ts, patches)
    rows = {t: [] for t in TABLES}

    rows["matches"].append({
        "match_id": mid,
        "start_time": datetime.fromtimestamp(ts, timezone.utc).replace(tzinfo=None),
        "duration_s": m["duration_s"],
        "winning_team": winner,
        "average_badge": m.get("average_badge"),
        "average_badge_team0": m.get("average_badge_team0"),
        "average_badge_team1": m.get("average_badge_team1"),
        "is_high_skill_range_parties": m.get("is_high_skill_range_parties"),
        "banned_hero_ids": json.dumps(m.get("banned_hero_ids") or []),
        "patch_date": patch_date,
        "patch_title": patch_title,
        "is_patch_day": is_patch_day,
    })

    for p in m["players"]:
        slot, team, hero = p["player_slot"], team_num(p["team"]), p["hero_id"]
        base = {"match_id": mid, "player_slot": slot, "team": team, "hero_id": hero}

        rows["players"].append({
            **base,
            "hero_name": heroes.get(hero),
            "won": team == winner,
            "kills": p.get("kills"), "deaths": p.get("deaths"), "assists": p.get("assists"),
            "net_worth": p.get("net_worth"), "last_hits": p.get("last_hits"),
            "denies": p.get("denies"), "level": p.get("player_level"),
            "assigned_lane": p.get("assigned_lane"),
            "hero_build_id": p.get("hero_build_id"),
            "pregame_hero_id": p.get("pregame_hero_id"),
        })

        # Split the raw item log into shop purchases and ability events.
        shop = []
        for it in p["items"]:
            info = items.get(it["item_id"])
            if info is None:
                unknown_items[it["item_id"]] += 1
                continue
            if info["type"] == "ability":
                levels = bin((it.get("upgrade_info") or 0) >> 16).count("1")
                rows["abilities"].append({
                    **base, "ability_id": it["item_id"], "ability_name": info["name"],
                    "time_s": it["game_time_s"],
                    "event": "unlock" if levels <= 1 else "upgrade",
                    "ability_level": max(levels - 1, 0),
                })
            elif info["type"] == "upgrade":
                shop.append((it, info))

        shop.sort(key=lambda x: x[0]["game_time_s"])
        by_time = {}
        for it, info in shop:
            by_time.setdefault(it["game_time_s"], []).append(info)

        for order, (it, info) in enumerate(shop):
            sold = it.get("sold_time_s") or 0
            end_state, into = "kept", None
            if sold:
                # A component "sells" the moment you buy the item it builds into.
                # The API marks those with flags = 1 (reliable, also for old recipes);
                # the recipe in today's item list tells us which item it went into.
                near = [c for t in range(sold - UPGRADE_WINDOW_S, sold + UPGRADE_WINDOW_S + 1)
                        for c in by_time.get(t, [])]
                recipe = [c for c in near if info["class_name"] in (c.get("component_items") or [])]
                if recipe:
                    end_state, into = "upgraded", recipe[0]["id"]
                elif it.get("flags") == 1:
                    end_state = "upgraded"
                    # Recipe changed since: take the priciest item bought in the same slot
                    # at that second, else the priciest item bought at that second.
                    same_slot = [c for c in near if c.get("item_slot_type") == info.get("item_slot_type")]
                    pool = same_slot or near
                    if pool:
                        into = max(pool, key=lambda c: c.get("cost") or 0)["id"]
                else:
                    end_state = "sold"
            rows["purchases"].append({
                **base, "buy_order": order,
                "item_id": it["item_id"], "item_name": info["name"],
                "slot_type": info.get("item_slot_type"), "tier": info.get("item_tier"),
                "cost": info.get("cost"), "is_active_item": info.get("is_active_item"),
                "bought_at_s": it["game_time_s"],
                "removed_at_s": sold or None,
                "end_state": end_state, "upgraded_into_item_id": into,
                "imbued_ability_id": it.get("imbued_ability_id") or None,
                "flags": it.get("flags"),
            })

        times = p.get("stats_time_stamp_s") or []
        for k, t in enumerate(times):
            snap = {**base, "time_s": t}
            for c in STAT_COLUMNS:
                series = p.get("stats_" + c) or []
                snap[c] = series[k] if k < len(series) else None
            rows["snapshots"].append(snap)

    for o in m.get("objectives") or []:
        rows["objectives"].append({
            "match_id": mid, "kind": "building", "objective": o.get("team_objective"),
            "owner_team": team_num(o["team"]) if o.get("team") is not None else None,
            "destroyed_at_s": o.get("destroyed_time_s"),
        })
    for b in m.get("mid_boss") or []:
        rows["objectives"].append({
            "match_id": mid, "kind": "mid_boss", "objective": "MidBoss",
            "owner_team": team_num(b["team_claimed"]) if b.get("team_claimed") else None,
            "destroyed_at_s": b.get("destroyed_time_s"),
        })
    return rows


# ---------------------------------------------------------------- per-file driver
def clean_file(path, items, heroes, patches, force=False, out_dir=CLEAN_DIR):
    day = os.path.basename(path).replace("matches_", "").replace(".ndjson.gz", "")
    marker = os.path.join(out_dir, "matches", f"{day}.parquet")
    if os.path.exists(marker) and not force:
        return None

    out = {t: [] for t in TABLES}
    reasons, unknown = Counter(), Counter()
    seen, total = set(), 0
    with gzip.open(path, "rt", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            m = json.loads(line)
            total += 1
            if m["match_id"] in seen:
                reasons["duplicate"] += 1
                continue
            seen.add(m["match_id"])
            r = drop_reason(m)
            if r:
                reasons[r] += 1
                continue
            for t, rows in parse_match(m, items, heroes, patches, unknown).items():
                out[t].extend(rows)

    for t in TABLES:
        os.makedirs(os.path.join(out_dir, t), exist_ok=True)
        pd.DataFrame(out[t]).to_parquet(os.path.join(out_dir, t, f"{day}.parquet"), index=False)

    purchases = pd.DataFrame(out["purchases"])
    report = {
        "file": os.path.basename(path), "matches_in": total,
        "matches_kept": len(out["matches"]), "dropped": dict(reasons),
        "shop_purchases": len(purchases), "ability_events": len(out["abilities"]),
        "purchase_end_states": purchases["end_state"].value_counts().to_dict() if len(purchases) else {},
        "unknown_item_ids": {str(k): v for k, v in unknown.items()},
    }
    with open(os.path.join(out_dir, f"report_{day}.json"), "w") as f:
        json.dump(report, f, indent=2)
    return report


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--files", nargs="*", help="specific raw files (default: all in data/raw)")
    ap.add_argument("--out", default=CLEAN_DIR, help="output folder (default: data/clean)")
    args = ap.parse_args()

    items, heroes, patches = load_assets()
    files = args.files or sorted(glob.glob(os.path.join(RAW_DIR, "*.ndjson.gz")))
    if not files:
        print("No raw files found in data/raw. Run scripts/download.py first.")
        return
    for path in files:
        rep = clean_file(path, items, heroes, patches, args.force, args.out)
        if rep is None:
            print(f"{os.path.basename(path)}: already cleaned, skipping")
        else:
            print(f"{rep['file']}: kept {rep['matches_kept']}/{rep['matches_in']} matches, "
                  f"{rep['shop_purchases']} shop purchases, dropped {rep['dropped']}")


if __name__ == "__main__":
    main()
