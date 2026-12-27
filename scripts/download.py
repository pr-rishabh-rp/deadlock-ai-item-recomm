"""
Phase 1: download Deadlock match data from the community Deadlock API.

Downloads ranked, normal-mode matches in a date range and a rank range, plus the
hero / item / rank / patch reference lists. Run it from the project folder:

    python scripts/download.py
    python scripts/download.py --start 2026-09-30 --end 2026-12-10 --min-badge 91

Output:
    data/assets/{items,heroes,ranks,patches}.json
    data/raw/matches_YYYY-MM-DD.ndjson.gz   (one JSON match per line, one file per day)

It is safe to stop and re-run: days that already have a finished file are skipped.
Badge = rank tier * 10 + subrank (91 = Phantom 1, 111 = Eternus 1).
"""

import argparse
import datetime as dt
import gzip
import json
import os
import sys
import time
from collections import deque

import requests

API = "https://api.deadlock-api.com"
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RAW_DIR = os.path.join(ROOT, "data", "raw")
ASSET_DIR = os.path.join(ROOT, "data", "assets")

PAGE_SIZE = 1000          # matches per request (API maximum is 10000)
PAUSE_S = 1.0             # pause between requests, to stay polite
TIMEOUT_S = 120

# Per-player time series kept from the 3-minute snapshots.
STAT_COLUMNS = [
    "time_stamp_s", "net_worth", "level", "kills", "deaths", "assists",
    "player_damage", "player_damage_taken", "player_healing", "creep_kills",
    "denies", "ability_points", "max_health", "weapon_power", "tech_power",
    "damage_mitigated", "self_healing", "heal_prevented",
]

# Bulky fields we never use; dropped before saving to keep files small.
DROP_MATCH = ["match_tracked_stats", "team0_tracked_stats", "team1_tracked_stats",
              "corrupted_penalty_seed"]
DROP_PLAYER = ["accolades", "hero_xp_rewards", "power_up_buffs", "hero_release_votes",
               "player_tracked_stats", "player_rank_initial_flat_progress",
               "player_rank_final_flat_progress", "player_rank_desired_progress_change",
               "player_rank_initial_calibration_games",
               "player_rank_initial_demotion_protection_games",
               "player_rank_consumed_demotion_protection", "player_rank_initial_win_streak"]

session = requests.Session()
session.headers["User-Agent"] = "deadlock-item-recommender (masters project)"

# The API charges each request for the database megabytes it reads (response header
# X-CH-Read-Compressed-Bytes), x2.7 on the match endpoint. Limits per IP: 26,000 MB/min
# and 65,000 MB/hour; with a free API key, 520,000 MB/hour. We track our own spending
# over the last hour and pause BEFORE hitting the limit, instead of collecting 429s.
COST_FACTOR = 2.7
HOURLY_BUDGET = 60_000            # stays a little under the 65,000 MB/h IP limit
recent_costs = deque()            # (unix time, units) for requests in the last hour


def wait_for_budget():
    while True:
        now = time.time()
        while recent_costs and now - recent_costs[0][0] > 3600:
            recent_costs.popleft()
        spent = sum(c for _, c in recent_costs)
        biggest = max((c for _, c in recent_costs), default=0)
        if spent + biggest <= HOURLY_BUDGET:
            return
        wait = int(3600 - (now - recent_costs[0][0])) + 5
        print(f"  hourly budget nearly used ({spent:,.0f} of {HOURLY_BUDGET:,} MB); "
              f"pausing {wait // 60} min {wait % 60} s")
        time.sleep(min(wait, 600))


def get(path, params=None):
    """GET that paces itself and waits out 429 / 503 responses (never gives up on them)."""
    wait_for_budget()
    network_errors = 0
    while True:
        try:
            r = session.get(API + path, params=params, timeout=TIMEOUT_S)
        except requests.RequestException as e:
            network_errors += 1
            if network_errors > 10:
                raise
            wait = 10 * network_errors
            print(f"  network error ({e}); retrying in {wait}s")
            time.sleep(wait)
            continue
        read_mb = int(r.headers.get("X-CH-Read-Compressed-Bytes", 0) or 0) / 1e6
        if read_mb:
            recent_costs.append((time.time(), read_mb * COST_FACTOR))
        if r.status_code == 200:
            return r
        if r.status_code in (429, 502, 503, 504):
            wait = max(int(r.headers.get("Retry-After", 0) or 0), 30)
            print(f"  HTTP {r.status_code} (rate limit or busy server); waiting {wait}s")
            time.sleep(wait)
            continue
        raise RuntimeError(f"HTTP {r.status_code} for {r.url}: {r.text[:300]}")


def download_assets():
    os.makedirs(ASSET_DIR, exist_ok=True)
    for name, path in [("items", "/v1/assets/items"), ("heroes", "/v1/assets/heroes"),
                       ("ranks", "/v1/assets/ranks"), ("patches", "/v2/patches")]:
        data = get(path).json()
        with open(os.path.join(ASSET_DIR, f"{name}.json"), "w", encoding="utf-8") as f:
            json.dump(data, f)
        print(f"assets: {name} ({len(data)} entries)")


def slim(match):
    for k in DROP_MATCH:
        match.pop(k, None)
    for p in match.get("players", []):
        for k in DROP_PLAYER:
            p.pop(k, None)
    return match


def download_day(day, min_badge, max_badge):
    """Download every match that started on `day` (UTC) into one gzip file."""
    out_path = os.path.join(RAW_DIR, f"matches_{day.isoformat()}.ndjson.gz")
    if os.path.exists(out_path):
        return None  # already done
    start = int(dt.datetime.combine(day, dt.time(), dt.timezone.utc).timestamp())
    end = start + 86400 - 1
    params = {
        "include_info": "true", "include_more_info": "true",
        "include_objectives": "true", "include_mid_boss": "true",
        "include_player_info": "true", "include_player_items": "true",
        "extra_player_columns": ",".join("stats." + c for c in STAT_COLUMNS),
        "match_mode": "ranked", "game_mode": "normal",
        "min_unix_timestamp": start, "max_unix_timestamp": end,
        "min_average_badge": min_badge,
        "order_by": "match_id", "order_direction": "asc",
        "limit": PAGE_SIZE, "format": "ndjson",
    }
    if max_badge is not None:
        params["max_average_badge"] = max_badge

    tmp_path = out_path + ".part"
    count, last_id = 0, None
    with gzip.open(tmp_path, "wt", encoding="utf-8") as f:
        while True:
            if last_id is not None:
                params["min_match_id"] = last_id + 1
            text = get("/v1/matches/metadata", params).text
            lines = [ln for ln in text.splitlines() if ln.strip()]
            for ln in lines:
                m = slim(json.loads(ln))
                f.write(json.dumps(m, separators=(",", ":")) + "\n")
                last_id = m["match_id"]
            count += len(lines)
            time.sleep(PAUSE_S)
            if len(lines) < PAGE_SIZE:
                break
    os.replace(tmp_path, out_path)  # only finished days get the final name
    return count


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--start", default="2026-09-30", help="first day, UTC (YYYY-MM-DD)")
    ap.add_argument("--end", default=dt.date.today().isoformat(), help="last day, UTC")
    ap.add_argument("--min-badge", type=int, default=91, help="91 = Phantom 1 and above")
    ap.add_argument("--max-badge", type=int, default=None)
    ap.add_argument("--skip-assets", action="store_true")
    ap.add_argument("--api-key", default=os.environ.get("DEADLOCK_API_KEY"),
                    help="free Deadlock API key (8x higher hourly limit); "
                         "or set the DEADLOCK_API_KEY environment variable")
    args = ap.parse_args()

    global HOURLY_BUDGET
    if args.api_key:
        session.headers["X-API-KEY"] = args.api_key
        HOURLY_BUDGET = 500_000
        print("using API key: hourly budget 500,000 MB")

    os.makedirs(RAW_DIR, exist_ok=True)
    if not args.skip_assets:
        download_assets()

    day = dt.date.fromisoformat(args.start)
    last = dt.date.fromisoformat(args.end)
    total = 0
    while day <= last:
        t0 = time.time()
        n = download_day(day, args.min_badge, args.max_badge)
        if n is None:
            print(f"{day}: already downloaded, skipping")
        else:
            total += n
            print(f"{day}: {n} matches ({time.time() - t0:.0f}s)")
        day += dt.timedelta(days=1)
    print(f"done: {total} new matches")


if __name__ == "__main__":
    sys.exit(main())
