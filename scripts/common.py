"""
Shared helpers for the phase 4+ models: loading examples, turning them into features,
and scoring recommendations the same way for every model.

Metrics (one correct item per example, the item the player actually bought):
  Recall@k  share of examples where that item is in the model's top k
  NDCG@k    like Recall@k, but a hit at rank 1 counts more than a hit at rank k (1 / log2(rank + 1))
  MRR       mean of 1 / rank
Items the player already owns are never recommended (masked out) for every model.
"""

import csv
import glob
import json
import os
import time

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq
import scipy.sparse as sp

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
EXAMPLES = os.path.join(ROOT, "data", "examples")
RESULTS = os.path.join(ROOT, "results")
MODELS = os.path.join(ROOT, "models")
KS = (1, 3, 5, 10)
PHASES = [(0, 180, "0-3 min"), (180, 600, "3-10 min"), (600, 1200, "10-20 min"),
          (1200, 1800, "20-30 min"), (1800, 10**6, "30+ min")]
N_HEROES = 128  # hero ids are small integers; 128 leaves room for new heroes

SCALARS = ["time_s", "souls", "unspent_souls", "inventory_value", "level", "kills", "deaths",
           "assists", "damage_dealt", "damage_taken", "bullet_damage_taken",
           "ability_damage_taken", "team_souls", "enemy_souls", "souls_diff", "team_level",
           "enemy_level", "level_diff", "team_kills", "enemy_kills", "buildings_taken",
           "buildings_lost", "midboss_taken", "midboss_lost", "average_badge"]


# ------------------------------------------------------------------ vocabulary
def load_vocab():
    with open(os.path.join(ROOT, "data", "vocab", "items.json"), encoding="utf-8") as f:
        vocab = json.load(f)
    return vocab, len(vocab) + 1  # +1: index 0 is padding


# ------------------------------------------------------------------ loading
def split_files(split):
    """Example files belonging to a split ('train', 'val' or 'test'), by date."""
    files = sorted(glob.glob(os.path.join(EXAMPLES, "*.parquet")))
    out = []
    for f in files:
        first = pq.ParquetFile(f).read_row_group(0, columns=["split"]).column(0)[0].as_py()
        if first == split:
            out.append(f)
    return out


def load(split, columns, max_rows=None, seed=0):
    """Load columns of a split as one pyarrow Table. With max_rows, take an even random
    sample across days (so every day contributes)."""
    files = split_files(split)
    if not files:
        raise SystemExit(f"No example files for split '{split}' in {EXAMPLES}")
    rng = np.random.default_rng(seed)
    total = sum(pq.ParquetFile(f).metadata.num_rows for f in files)
    frac = 1.0 if not max_rows or max_rows >= total else max_rows / total
    parts = []
    for f in files:
        t = pq.read_table(f, columns=columns)
        if frac < 1.0:
            keep = np.flatnonzero(rng.random(t.num_rows) < frac)
            t = t.take(pa.array(keep))
        parts.append(t)
    return pa.concat_tables(parts)


# ------------------------------------------------------------------ list helpers
def list_to_csr(col, n_cols, nested=False):
    """list<int> (or list<list<int>>) column -> sparse count matrix, one row per example."""
    col = col.combine_chunks() if isinstance(col, pa.ChunkedArray) else col
    if nested:
        inner = col.flatten()
        values = inner.flatten().to_numpy(zero_copy_only=False)
        outer = np.asarray(col.offsets)
        inner_off = np.asarray(inner.offsets)
        row_off = inner_off[outer]
    else:
        values = col.flatten().to_numpy(zero_copy_only=False)
        row_off = np.asarray(col.offsets)
    n = len(row_off) - 1
    rows = np.repeat(np.arange(n), np.diff(row_off))
    m = sp.csr_matrix((np.ones(len(values), np.float32), (rows, values)), shape=(n, n_cols))
    m.sum_duplicates()
    return m


def last_item(col):
    """Last element of each list (0 when empty): the previous purchase."""
    col = col.combine_chunks() if isinstance(col, pa.ChunkedArray) else col
    off = np.asarray(col.offsets)
    vals = col.flatten().to_numpy(zero_copy_only=False)
    out = np.zeros(len(off) - 1, dtype=np.int64)
    has = np.diff(off) > 0
    out[has] = vals[off[1:][has] - 1]
    return out


def owned_mask(table, V):
    return list_to_csr(table.column("own_items"), V) > 0


def phase_of(time_s):
    t = np.asarray(time_s)
    out = np.empty(len(t), dtype=object)
    for lo, hi, name in PHASES:
        out[(t >= lo) & (t < hi)] = name
    return out


# ------------------------------------------------------------------ features (tree models)
FEATURE_COLUMNS = ["hero_id", "own_items", "history", "ally_heroes", "ally_items",
                   "enemy_heroes", "enemy_items"] + SCALARS


def feature_names(vocab):
    names = [v["name"] or str(v["id"]) for v in vocab]
    item = lambda pre: [f"{pre}:pad"] + [f"{pre}:{n}" for n in names]
    hero = lambda pre: [f"{pre}:hero{i}" for i in range(N_HEROES)]
    return (item("own") + item("ally_items") + item("enemy_items") + item("last_bought")
            + hero("hero") + hero("ally") + hero("enemy") + SCALARS)


def tree_features(table, V):
    """Sparse feature matrix: owned items, ally / enemy item counts, previous purchase,
    buyer / ally / enemy heroes, and the scalar game-state numbers."""
    n = table.num_rows
    hero = table.column("hero_id").to_numpy()
    last = last_item(table.column("history"))
    one_hot = lambda idx, width: sp.csr_matrix((np.ones(n, np.float32), (np.arange(n), idx)), shape=(n, width))
    # note: in a sparse matrix a stored 0 is dropped and read as "missing" by tree models;
    # for counts and numbers like kills that is harmless (trees learn where missing goes).
    dense = np.column_stack([table.column(c).to_numpy(zero_copy_only=False).astype(np.float32)
                             for c in SCALARS])
    blocks = [
        list_to_csr(table.column("own_items"), V),
        list_to_csr(table.column("ally_items"), V, nested=True),
        list_to_csr(table.column("enemy_items"), V, nested=True),
        one_hot(last, V),
        one_hot(hero, N_HEROES),
        list_to_csr(table.column("ally_heroes"), N_HEROES),
        list_to_csr(table.column("enemy_heroes"), N_HEROES),
        sp.csr_matrix(dense),
    ]
    return sp.hstack(blocks, format="csr", dtype=np.float32)


# ------------------------------------------------------------------ evaluation
def ranks_of(scores, labels, owned):
    """Rank (1 = top) of the true item in each row of `scores` (n x V), after masking
    padding and owned items. Items the model never scores should be -inf."""
    s = scores.astype(np.float32, copy=True)
    s[:, 0] = -np.inf
    if owned is not None:
        r, c = owned.nonzero()
        s[r, c] = -np.inf
    true = s[np.arange(len(labels)), labels]
    rank = (s > true[:, None]).sum(axis=1) + 1
    rank[~np.isfinite(true)] = 10**6  # the model cannot score this item at all
    return rank


def summarize(rank, time_s=None):
    def block(r):
        out = {"n": int(len(r)), "MRR": float(np.mean(1.0 / r))}
        for k in KS:
            hit = r <= k
            out[f"Recall@{k}"] = float(hit.mean())
            out[f"NDCG@{k}"] = float(np.where(hit, 1.0 / np.log2(r + 1), 0).mean())
        return out
    res = {"overall": block(rank)}
    if time_s is not None:
        ph = phase_of(time_s)
        res["by_phase"] = {name: block(rank[ph == name]) for _, _, name in PHASES if (ph == name).any()}
    return res


def evaluate(score_fn, table, V, chunk=100_000):
    """Score a table in chunks with score_fn(sub_table) -> (n x V) scores; return metrics."""
    ranks = []
    for start in range(0, table.num_rows, chunk):
        sub = table.slice(start, chunk)
        scores = score_fn(sub)
        ranks.append(ranks_of(scores, sub.column("label_idx").to_numpy(), owned_mask(sub, V)))
    rank = np.concatenate(ranks)
    return summarize(rank, table.column("time_s").to_numpy())


def evaluate_split(score_fn, split, columns, V, max_rows=None, chunk=100_000, seed=1):
    """Like evaluate(), but streams a whole split one day-file at a time to keep memory low.
    With max_rows, evaluates an even random sample across days."""
    files = split_files(split)
    total = sum(pq.ParquetFile(f).metadata.num_rows for f in files)
    frac = 1.0 if not max_rows or max_rows >= total else max_rows / total
    rng = np.random.default_rng(seed)
    cols = list(dict.fromkeys(columns + ["label_idx", "own_items", "time_s"]))
    ranks, times = [], []
    for f in files:
        t = pq.read_table(f, columns=cols)
        if frac < 1.0:
            t = t.take(pa.array(np.flatnonzero(rng.random(t.num_rows) < frac)))
        for start in range(0, t.num_rows, chunk):
            sub = t.slice(start, chunk)
            ranks.append(ranks_of(score_fn(sub), sub.column("label_idx").to_numpy(), owned_mask(sub, V)))
            times.append(sub.column("time_s").to_numpy())
    return summarize(np.concatenate(ranks), np.concatenate(times))


def save_results(model, split, metrics, extra=None):
    """Write results/<model>_<split>.json and add a line to results/summary.csv."""
    os.makedirs(RESULTS, exist_ok=True)
    payload = {"model": model, "split": split, "when": time.strftime("%Y-%m-%d %H:%M"),
               **(extra or {}), **metrics}
    with open(os.path.join(RESULTS, f"{model}_{split}.json"), "w") as f:
        json.dump(payload, f, indent=2)
    path = os.path.join(RESULTS, "summary.csv")
    new = not os.path.exists(path)
    o = metrics["overall"]
    with open(path, "a", newline="") as f:
        w = csv.writer(f)
        if new:
            w.writerow(["when", "model", "split", "n", "Recall@1", "Recall@3", "Recall@5",
                        "Recall@10", "NDCG@3", "NDCG@10", "MRR"])
        w.writerow([payload["when"], model, split, o["n"]] +
                   [round(o[k], 4) for k in ["Recall@1", "Recall@3", "Recall@5", "Recall@10",
                                              "NDCG@3", "NDCG@10", "MRR"]])


def print_results(model, split, metrics):
    o = metrics["overall"]
    print(f"\n{model} on {split} ({o['n']:,} examples): "
          f"Recall@1 {o['Recall@1']:.3f} | Recall@3 {o['Recall@3']:.3f} | "
          f"Recall@10 {o['Recall@10']:.3f} | NDCG@10 {o['NDCG@10']:.3f} | MRR {o['MRR']:.3f}")
    for name, b in metrics.get("by_phase", {}).items():
        print(f"   {name:>9}: Recall@3 {b['Recall@3']:.3f}  ({b['n']:,})")
