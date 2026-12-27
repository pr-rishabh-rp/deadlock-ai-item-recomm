"""
Phase 1b: download the extra per-player data that download.py leaves out.

    python scripts/download_extras.py                      # every day already in data/raw
    python scripts/download_extras.py --start 2026-11-01   # from a given day

For the same matches (same filters as download.py), it fetches:
  - damage taken by type and distance, per 3-minute tick  (custom_user_stats_deltas)
  - every death: time, killer's player slot, respawn time   (death_details)
  - kills split into bullet / ability / melee, per tick     (stats.*_kills)

Output: data/raw_extras/extras_YYYY-MM-DD.ndjson.gz (one match per line).
Shares download.py's rate-limit pacing and API key option; safe to stop and re-run.
"""

import argparse
import datetime as dt
import glob
import gzip
import json
import os
import re
import time

import download as dl  # same folder: reuses get(), pacing and settings

OUT_DIR = os.path.join(dl.ROOT, "data", "raw_extras")

EXTRA_COLUMNS = [
    "custom_user_stats_deltas",
    "death_details.game_time_s", "death_details.killer_player_slot",
    "death_details.death_duration_s",
    "stats.time_stamp_s", "stats.bullet_kills", "stats.ability_kills", "stats.melee_kills",
]
# custom_user_stats_deltas has ~60 keys; keep only damage taken by type and distance.
KEEP_CUSTOM = re.compile(r"^Incoming (Bullet|Ability) Dist##")
PLAYER_KEYS = ["player_slot", "team", "hero_id",
               "death_details_game_time_s", "death_details_killer_player_slot",
               "death_details_death_duration_s", "stats_time_stamp_s",
               "stats_bullet_kills", "stats_ability_kills", "stats_melee_kills"]


def slim(m):
    players = []
    for p in m.get("players", []):
        q = {k: p.get(k) for k in PLAYER_KEYS}
        custom = p.get("custom_user_stats_deltas") or {}
        q["incoming_damage_deltas"] = {k: v for k, v in custom.items() if KEEP_CUSTOM.match(k)}
        players.append(q)
    return {"match_id": m["match_id"], "players": players}


def download_day(day, min_badge, max_badge):
    out_path = os.path.join(OUT_DIR, f"extras_{day.isoformat()}.ndjson.gz")
    if os.path.exists(out_path):
        return None
    start = int(dt.datetime.combine(day, dt.time(), dt.timezone.utc).timestamp())
    params = {
        "extra_player_columns": ",".join(EXTRA_COLUMNS),
        "match_mode": "ranked", "game_mode": "normal",
        "min_unix_timestamp": start, "max_unix_timestamp": start + 86400 - 1,
        "min_average_badge": min_badge,
        "order_by": "match_id", "order_direction": "asc",
        "limit": dl.PAGE_SIZE, "format": "ndjson",
    }
    if max_badge is not None:
        params["max_average_badge"] = max_badge
    tmp_path = out_path + ".part"
    count, last_id = 0, None
    with gzip.open(tmp_path, "wt", encoding="utf-8") as f:
        while True:
            if last_id is not None:
                params["min_match_id"] = last_id + 1
            lines = [ln for ln in dl.get("/v1/matches/metadata", params).text.splitlines() if ln.strip()]
            for ln in lines:
                m = slim(json.loads(ln))
                f.write(json.dumps(m, separators=(",", ":")) + "\n")
                last_id = m["match_id"]
            count += len(lines)
            time.sleep(dl.PAUSE_S)
            if len(lines) < dl.PAGE_SIZE:
                break
    os.replace(tmp_path, out_path)
    return count


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--start", help="first day, UTC (default: first day in data/raw)")
    ap.add_argument("--end", help="last day, UTC (default: last day in data/raw)")
    ap.add_argument("--min-badge", type=int, default=91)
    ap.add_argument("--max-badge", type=int, default=None)
    ap.add_argument("--api-key", default=os.environ.get("DEADLOCK_API_KEY"))
    args = ap.parse_args()

    if args.api_key:
        dl.session.headers["X-API-KEY"] = args.api_key
        dl.HOURLY_BUDGET = 500_000
        print("using API key: hourly budget 500,000 MB")

    days = sorted(os.path.basename(p)[8:18] for p in glob.glob(os.path.join(dl.RAW_DIR, "matches_*.ndjson.gz")))
    if args.start:
        days = [d for d in days if d >= args.start]
    if args.end:
        days = [d for d in days if d <= args.end]
    if not days:
        print("No matching days in data/raw. Run scripts/download.py first.")
        return
    os.makedirs(OUT_DIR, exist_ok=True)
    total = 0
    for d in days:
        t0 = time.time()
        n = download_day(dt.date.fromisoformat(d), args.min_badge, args.max_badge)
        if n is None:
            print(f"{d}: already downloaded, skipping")
        else:
            total += n
            print(f"{d}: {n} matches ({time.time() - t0:.0f}s)")
    print(f"done: {total} new matches")


if __name__ == "__main__":
    main()
