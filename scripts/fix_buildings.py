"""
Repair buildings_taken / buildings_lost in the existing example files, without rebuilding them.

    python scripts/fix_buildings.py

The objectives table gives destroyed_at_s = 0 for buildings that were never destroyed. The first
version of build_examples.py counted those as destroyed at second 0, and since they are mostly the
winning team's surviving buildings, the two columns leaked who won. build_examples.py is fixed;
this script recomputes the two columns of every data/examples/<day>.parquet from
data/clean/objectives/<day>.parquet with the fixed rule and rewrites the file. Safe to run again.
"""

import glob
import os

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
EXAMPLES = os.path.join(ROOT, "data", "examples")
OBJECTIVES = os.path.join(ROOT, "data", "clean", "objectives")


def fixed_counts(ex, objs):
    """buildings taken / lost by the buyer's team up to each decision (only real destructions)."""
    o = objs[(objs.kind == "building") & (objs.destroyed_at_s > 0)]
    times = {k: np.sort(g.destroyed_at_s.to_numpy()) for k, g in o.groupby(["match_id", "owner_team"])}
    taken = np.zeros(len(ex), np.int64)
    lost = np.zeros(len(ex), np.int64)
    empty = np.empty(0)
    for (mid, team), r in ex.groupby(["match_id", "team"]).indices.items():
        t = ex.time_s.to_numpy()[r]
        # owner_team is the team that LOST the building; same <= rule as build_examples
        taken[r] = np.searchsorted(times.get((mid, 1 - team), empty), t, side="right")
        lost[r] = np.searchsorted(times.get((mid, team), empty), t, side="right")
    return taken, lost


def main():
    for path in sorted(glob.glob(os.path.join(EXAMPLES, "*.parquet"))):
        day = os.path.basename(path)[:10]
        obj_path = os.path.join(OBJECTIVES, f"{day}.parquet")
        if not os.path.exists(obj_path):
            print(f"{day}: no objectives file, skipped", flush=True)
            continue
        table = pq.read_table(path)
        ex = table.select(["match_id", "team", "time_s"]).to_pandas()
        taken, lost = fixed_counts(ex, pd.read_parquet(obj_path))
        old_t = table.column("buildings_taken").to_numpy()
        old_l = table.column("buildings_lost").to_numpy()
        for name, val in (("buildings_taken", taken), ("buildings_lost", lost)):
            i = table.schema.get_field_index(name)
            table = table.set_column(i, name, pa.array(val, type=table.schema.field(name).type))
        tmp = path + ".tmp"
        pq.write_table(table, tmp, compression="zstd")
        os.replace(tmp, path)
        print(f"{day}: {len(ex):,} rows, changed buildings_taken in {100 * np.mean(old_t != taken):.1f}% "
              f"and buildings_lost in {100 * np.mean(old_l != lost):.1f}%", flush=True)


if __name__ == "__main__":
    main()
