"""
Phase 2b: turn data/raw_extras into two more tables, for the matches clean.py kept.

    python scripts/clean_extras.py          # run after clean.py and download_extras.py
    python scripts/clean_extras.py --force

    deaths            one row per death: time, victim, killer (slot and team), respawn time
    snapshot_extras   per player every 3 min: bullet / ability damage taken (running totals)
                      and bullet / ability / melee kills (running totals)

Join snapshot_extras to snapshots on (match_id, player_slot, time_s).
"""

import argparse
import glob
import gzip
import json
import os
from itertools import accumulate

import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
EXTRA_DIR = os.path.join(ROOT, "data", "raw_extras")
CLEAN_DIR = os.path.join(ROOT, "data", "clean")


def team_num(t):
    return int(t.replace("Team", "")) if isinstance(t, str) else int(t)


def running_total(deltas_by_key, prefix, n):
    """Sum the per-distance delta arrays for one damage type, then turn deltas into totals."""
    per_tick = [0] * n
    for key, deltas in deltas_by_key.items():
        if key.startswith(prefix):
            for i, v in enumerate(deltas[:n]):
                per_tick[i] += v
    return list(accumulate(per_tick))


def parse(m, deaths, snaps):
    mid = m["match_id"]
    team_of = {p["player_slot"]: team_num(p["team"]) for p in m["players"]}
    for p in m["players"]:
        slot, team = p["player_slot"], team_of[p["player_slot"]]
        times = p.get("death_details_game_time_s") or []
        killers = p.get("death_details_killer_player_slot") or []
        durations = p.get("death_details_death_duration_s") or []
        for i, t in enumerate(times):
            k = killers[i] if i < len(killers) else None
            deaths.append({
                "match_id": mid, "victim_slot": slot, "victim_team": team,
                "victim_hero_id": p["hero_id"], "time_s": t,
                "killer_slot": k if k in team_of else None,
                "killer_team": team_of.get(k),
                "respawn_s": durations[i] if i < len(durations) else None,
            })
        ticks = p.get("stats_time_stamp_s") or []
        dmg = p.get("incoming_damage_deltas") or {}
        bullet = running_total(dmg, "Incoming Bullet Dist##", len(ticks))
        ability = running_total(dmg, "Incoming Ability Dist##", len(ticks))
        kb = p.get("stats_bullet_kills") or []
        ka = p.get("stats_ability_kills") or []
        km = p.get("stats_melee_kills") or []
        for i, t in enumerate(ticks):
            snaps.append({
                "match_id": mid, "player_slot": slot, "team": team, "time_s": t,
                "bullet_damage_taken": bullet[i], "ability_damage_taken": ability[i],
                "bullet_kills": kb[i] if i < len(kb) else None,
                "ability_kills": ka[i] if i < len(ka) else None,
                "melee_kills": km[i] if i < len(km) else None,
            })


def clean_day(path, force):
    day = os.path.basename(path)[7:17]
    out_marker = os.path.join(CLEAN_DIR, "deaths", f"{day}.parquet")
    kept_path = os.path.join(CLEAN_DIR, "matches", f"{day}.parquet")
    if not os.path.exists(kept_path):
        return f"{day}: no cleaned matches yet (run clean.py first), skipping"
    if os.path.exists(out_marker) and not force:
        return f"{day}: already cleaned, skipping"
    kept = set(pd.read_parquet(kept_path, columns=["match_id"]).match_id)
    deaths, snaps, seen, matched = [], [], set(), 0
    with gzip.open(path, "rt", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            m = json.loads(line)
            if m["match_id"] not in kept or m["match_id"] in seen:
                continue
            seen.add(m["match_id"])
            matched += 1
            parse(m, deaths, snaps)
    for name, rows in (("deaths", deaths), ("snapshot_extras", snaps)):
        os.makedirs(os.path.join(CLEAN_DIR, name), exist_ok=True)
        pd.DataFrame(rows).to_parquet(os.path.join(CLEAN_DIR, name, f"{day}.parquet"), index=False)
    return (f"{day}: extras for {matched}/{len(kept)} kept matches, "
            f"{len(deaths)} deaths, {len(snaps)} snapshot rows")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()
    files = sorted(glob.glob(os.path.join(EXTRA_DIR, "extras_*.ndjson.gz")))
    if not files:
        print("No files in data/raw_extras. Run scripts/download_extras.py first.")
        return
    for path in files:
        print(clean_day(path, args.force))


if __name__ == "__main__":
    main()
