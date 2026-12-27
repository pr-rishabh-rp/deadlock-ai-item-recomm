"""
Counter value: which items raise the chance of winning against which enemy heroes?

    python scripts/counter_value.py                 # training days only (default)
    python scripts/counter_value.py --days 5        # quick look at the first 5 training days
    python scripts/counter_value.py --refit         # reuse the cached rows and win model, refit only

No hand-written rules. The candidate counters are the items in Valve's own shop filters
(data/assets/shop_filters_ingame.json): every Disruption item, plus the Defense filters Anti-CC,
Invulnerability, Debuff / Physical / Spirit / Melee / Slow Resistance. Everything else is learned.

Unit: one purchase decision (one row of data/examples) at 5 minutes or later.
Question: when a player buys counter C at a given moment, instead of whatever else they could
have bought, do they win more often when hero H is on the enemy team than when H is not?

  1. Win model from the game state only (time, soul/level/kill gaps, objectives, rank, each
     player's soul lead, the 12 heroes, patch). XGBoost, cross-fitted by match: every row's
     baseline win chance comes from a model that never saw that match.
  2. For each item C, a logistic regression on the decisions where the buyer does not own C yet,
     using the baseline as an offset:
       buy C now (separately per buyer hero, game phase and how many allies already own C)
       + H on enemy team, and H's soul lead over the lobby average      (controls)
       + buy C x H on enemy team                                         <- counter value
       + buy C x H on enemy team x H's soul lead                         <- grows when H is fed?
       + buy C x H on enemy team x an ally already owns C                <- second copy worth less?
       + buy C x H on OWN team                                           <- placebo, should be ~0
     Standard errors are clustered by match.
  3. The same per filter (Anti-Healing, Stun, Silence, ...): "buy any item of the filter" among
     players who own none of it, with team coverage = allies owning one.
  4. Placebos: the same fits for common items that are in none of the counter filters, and for
     random groups of them. Their "counter values" show how big an effect pure noise and
     selection produce; counter results are scaled by that spread before testing (z_adj, q).

Writes results/counters/value/:
  pairs.csv              every (item or filter, enemy hero) with enough purchases
  baseline_quality.csv   how good the win model is (log-loss, AUC, calibration by decile)
  summary.txt            headline numbers, placebo checks, strongest counters
Caches the prepared rows in data/cache/ (several GB on the full data; delete when done).

Effects are in win-percentage points at the typical win chance of the players who bought the
item against that hero. They are associations adjusted for the game state, not experiments:
players react to things the data does not show, which mostly pulls counter values towards zero
(a counter is bought because things are going badly). The placebos measure that.
"""

import argparse
import glob
import json
import os
import time

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import scipy.sparse as sp
from scipy.special import expit
from scipy.stats import norm

import common as C

OUT = os.path.join(C.RESULTS, "counters", "value")
CACHE = os.path.join(C.ROOT, "data", "cache")
MIN_TIME = 300                          # decisions from 5 minutes on
PHASE_EDGES = [900, 1800]               # buy-C effect allowed to differ <15, 15-30, 30+ minutes
COUNTER_FILTERS = ["Disruption", "Defense/Anti-CC", "Defense/Invulnerability", "Defense/Debuff Resistance",
                   "Defense/Physical Resistance", "Defense/Spirit Resistance", "Defense/Melee Resistance",
                   "Defense/Slow Resistance"]
THREAT_POINTS = (-3.0, 0.0, 3.0)        # thousands of souls vs lobby average, for the report
SCALARS = ["time_s", "souls", "unspent_souls", "inventory_value", "level", "kills", "deaths", "assists",
           "damage_dealt", "damage_taken", "team_souls", "enemy_souls", "souls_diff", "team_level",
           "enemy_level", "level_diff", "team_kills", "enemy_kills", "buildings_taken", "buildings_lost",
           "midboss_taken", "midboss_lost", "average_badge"]
COLUMNS = ["match_id", "label_idx", "hero_id", "won", "own_items", "ally_heroes", "ally_items",
           "enemy_heroes", "ally_souls_each", "enemy_souls_each", "patch_date"] + SCALARS


# ------------------------------------------------------------------ shop filters
def load_filters(idx):
    with open(os.path.join(C.ROOT, "data", "assets", "shop_filters_ingame.json"), encoding="utf-8") as f:
        flt = json.load(f)["filters"]
    items = {k: sorted({idx[n] for tier in v.values() for n in tier}) for k, v in flt.items()}
    counter_items = sorted({i for k in COUNTER_FILTERS for i in items[k]})
    groups = {k.split("/")[-1]: v for k, v in items.items()
              if k.startswith("Disruption/") or k in COUNTER_FILTERS[1:]}
    member = {}                                         # item -> the filters it is in (for the report)
    for k, v in items.items():
        for i in v:
            member.setdefault(i, []).append(k.split("/")[-1])
    return counter_items, groups, member


# ------------------------------------------------------------------ loading
def fixed(col, n, width, dtype):
    """list column with `width` values per row -> (n, width) array."""
    col = col.combine_chunks() if isinstance(col, pa.ChunkedArray) else col
    off = np.asarray(col.offsets)
    if not np.all(np.diff(off) == width):
        raise SystemExit(f"expected {width} values per row in a list column")
    return np.asarray(col.flatten().to_numpy(zero_copy_only=False), dtype=dtype).reshape(n, width)


def load_day(path, V, is_counter, group_cols, p_counter, p_other, rng):
    t = pq.read_table(path, columns=COLUMNS)
    y = t.column("label_idx").to_numpy()
    ts = t.column("time_s").to_numpy()
    p_keep = np.where(is_counter[y], p_counter, p_other)
    keep = np.flatnonzero((ts >= MIN_TIME) & (rng.random(len(y)) < p_keep))
    t = t.take(pa.array(keep))
    n = t.num_rows
    d = {"w": (1.0 / p_keep[keep]).astype(np.float32)}
    d["m"] = t.column("match_id").to_numpy()
    d["y"] = t.column("label_idx").to_numpy().astype(np.int16)
    d["hero"] = t.column("hero_id").to_numpy().astype(np.int16)
    d["won"] = t.column("won").to_numpy(zero_copy_only=False).astype(np.int8)
    d["patch"] = np.asarray(t.column("patch_date").to_numpy(zero_copy_only=False)).astype(str)
    d["X"] = np.column_stack([t.column(c).to_numpy().astype(np.float32) for c in SCALARS])
    d["eh"] = fixed(t.column("enemy_heroes"), n, 6, np.int16)
    d["ah"] = fixed(t.column("ally_heroes"), n, 5, np.int16)
    es = fixed(t.column("enemy_souls_each"), n, 6, np.float32)
    al = fixed(t.column("ally_souls_each"), n, 5, np.float32)
    me = t.column("souls").to_numpy().astype(np.float32)
    lobby = (es.sum(1) + al.sum(1) + me) / 12
    d["elead"] = es - lobby[:, None]                             # each enemy's souls vs lobby average
    d["lead"] = np.column_stack([me - lobby, d["elead"].max(1), d["elead"].min(1),
                                 (al - lobby[:, None]).max(1)]).astype(np.float32)
    own = C.list_to_csr(t.column("own_items"), V).tocsr()
    own.data[:] = 1
    d["own"] = own.astype(np.uint8)
    # allies owning each item: one row per ally, then count allies per decision
    col = t.column("ally_items").combine_chunks()
    inner = col.flatten()
    per_ally = C.list_to_csr(inner, V).tocsr()
    per_ally.data[:] = 1
    outer = np.asarray(col.offsets)
    rows = np.repeat(np.arange(n), np.diff(outer))
    R = sp.csr_matrix((np.ones(len(rows), np.float32), (rows, np.arange(len(rows)))), shape=(n, len(rows)))
    d["ally"] = (R @ per_ally).astype(np.uint8).tocsr()
    d["own_g"] = np.column_stack([np.asarray(own[:, c].sum(1)).ravel() > 0 for c in group_cols]).astype(np.uint8)
    d["ally_g"] = np.column_stack([R @ (np.asarray(per_ally[:, c].sum(1)).ravel() > 0).astype(np.float32)
                                   for c in group_cols]).astype(np.uint8)
    return d


def load_rows(args, V, is_counter, group_cols):
    files = sorted(glob.glob(os.path.join(C.EXAMPLES, "*.parquet")))
    files = [f for f in files
             if pq.ParquetFile(f).read_row_group(0, columns=["split"]).column(0)[0].as_py() in args.splits]
    files = files[:args.days]
    if not files:
        raise SystemExit("no example files for the chosen splits")
    rng = np.random.default_rng(0)
    parts = []
    for f in files:
        t0 = time.time()
        parts.append(load_day(f, V, is_counter, group_cols, args.p_counter, args.p_other, rng))
        print(f"  {os.path.basename(f)}: {len(parts[-1]['y']):,} rows kept ({time.time() - t0:.0f}s)", flush=True)
    d = {}
    for k in parts[0]:
        v = [p[k] for p in parts]
        d[k] = sp.vstack(v).tocsr() if sp.issparse(v[0]) else np.concatenate(v)
    return d


def save_cache(d, path):
    os.makedirs(path, exist_ok=True)
    for k, v in d.items():
        if sp.issparse(v):
            sp.save_npz(os.path.join(path, f"{k}.npz"), v, compressed=False)
        else:
            np.save(os.path.join(path, f"{k}.npy"), v)


def load_cache(path):
    d = {}
    for f in os.listdir(path):
        k, ext = os.path.splitext(f)
        d[k] = sp.load_npz(os.path.join(path, f)).tocsr() if ext == ".npz" else np.load(os.path.join(path, f))
    return d


# ------------------------------------------------------------------ 1. baseline win model
def baseline_features(d, hero_ids):
    nH = len(hero_ids)
    pos = {h: i for i, h in enumerate(hero_ids)}
    lut = np.full(max(hero_ids) + 1, -1)
    lut[hero_ids] = np.arange(nH)
    n = len(d["y"])
    comp = np.zeros((n, nH), np.float32)
    rr = np.arange(n)
    comp[rr, lut[d["hero"]]] += 1
    for j in range(5):
        comp[rr, lut[d["ah"][:, j]]] += 1
    for j in range(6):
        comp[rr, lut[d["eh"][:, j]]] -= 1
    patch = pd.factorize(d["patch"], sort=True)[0].astype(np.float32)
    return np.column_stack([d["X"], d["lead"], patch, comp]), lut


def fit_baseline(F, won, w, m, device, rounds, max_train):
    import xgboost as xgb
    fold = (m % 2).astype(int)
    margin = np.zeros(len(won), np.float32)
    rng = np.random.default_rng(1)
    params = dict(objective="binary:logistic", eval_metric="logloss", tree_method="hist", max_depth=6,
                  eta=0.08, subsample=0.8, colsample_bytree=0.8, min_child_weight=50, device=device)
    for k in (0, 1):
        tr = np.flatnonzero(fold == k)
        if len(tr) > max_train:
            tr = rng.choice(tr, max_train, replace=False)
        stop = rng.random(len(tr)) < 0.05                           # early stopping inside the fold
        dtr = xgb.QuantileDMatrix(F[tr[~stop]], label=won[tr[~stop]], weight=w[tr[~stop]])
        dva = xgb.DMatrix(F[tr[stop]], label=won[tr[stop]], weight=w[tr[stop]])
        try:
            bst = xgb.train(params, dtr, rounds, evals=[(dva, "holdout")], early_stopping_rounds=30,
                            verbose_eval=False)
        except xgb.core.XGBoostError:
            params["device"] = "cpu"
            bst = xgb.train(params, dtr, rounds, evals=[(dva, "holdout")], early_stopping_rounds=30,
                            verbose_eval=False)
        other = np.flatnonzero(fold != k)
        for s in range(0, len(other), 1_000_000):
            ch = other[s:s + 1_000_000]
            margin[ch] = bst.inplace_predict(F[ch], predict_type="margin",
                                             iteration_range=(0, bst.best_iteration + 1))
        print(f"  win model fold {k}: {len(tr):,} rows, {bst.best_iteration + 1} trees", flush=True)
    return margin


def auc_of(p, y):
    ranks = pd.Series(p).rank().to_numpy()
    pos = y == 1
    n1, n0 = float(pos.sum()), float((~pos).sum())    # floats: Windows numpy sums overflow as int32
    return (ranks[pos].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)


def baseline_quality(margin, won, w, time_s):
    p = expit(margin.astype(np.float64))
    eps = 1e-7
    ll = -np.average(won * np.log(p + eps) + (1 - won) * np.log(1 - p + eps), weights=w)
    base = np.average(won, weights=w)
    ll0 = -(base * np.log(base) + (1 - base) * np.log(1 - base))
    auc = auc_of(p, won)
    rows = [{"what": "all", "log_loss": ll, "log_loss_no_model": ll0, "auc": auc}]
    q = pd.qcut(p, 10, labels=False, duplicates="drop")
    for b in np.unique(q):
        s = q == b
        rows.append({"what": f"decile {b + 1}", "predicted": np.average(p[s], weights=w[s]),
                     "actual": np.average(won[s], weights=w[s]), "rows": int(s.sum())})
    for lo, hi, name in C.PHASES:
        s = (time_s >= lo) & (time_s < hi)
        if s.sum() > 100:
            rows.append({"what": name, "predicted": np.average(p[s], weights=w[s]),
                         "actual": np.average(won[s], weights=w[s]), "rows": int(s.sum()),
                         "auc": auc_of(p[s], won[s])})
    return pd.DataFrame(rows)


# ------------------------------------------------------------------ 2. per-item / per-filter fits
def design(T, cov, hb, phase, eh, ah, thr, nH):
    """Sparse design matrix, one row per decision. Column blocks (nH = number of heroes):
    intercept | ally owns 1 | ally owns 2+ | buy x phase 15-30 | buy x phase 30+ | buy x ally owns 1 |
    buy x ally owns 2+ | buy x buyer hero | H enemy | H enemy x lead | buy x H enemy |
    buy x H enemy x lead | buy x H enemy x ally owns it | buy x H ally"""
    n = len(T)
    b = {"hb": 7, "E": 7 + nH, "Et": 7 + 2 * nH, "TE": 7 + 3 * nH, "TEt": 7 + 4 * nH,
         "TEc": 7 + 5 * nH, "TA": 7 + 6 * nH}
    P = 7 + 7 * nH
    Tf = T.astype(np.float32)
    has = (cov >= 1).astype(np.float32)
    rr, cc, vv = [np.arange(n)], [np.zeros(n, int)], [np.ones(n, np.float32)]

    def add(rows, cols, vals):
        nz = vals != 0
        rr.append(rows[nz]); cc.append(cols[nz]); vv.append(vals[nz].astype(np.float32))

    ar = np.arange(n)
    add(ar, np.full(n, 1), (cov == 1).astype(np.float32))
    add(ar, np.full(n, 2), (cov >= 2).astype(np.float32))
    add(ar, np.full(n, 3), Tf * (phase == 1))
    add(ar, np.full(n, 4), Tf * (phase == 2))
    add(ar, np.full(n, 5), Tf * (cov == 1))
    add(ar, np.full(n, 6), Tf * (cov >= 2))
    add(ar, b["hb"] + hb, Tf)
    for j in range(eh.shape[1]):
        ok = eh[:, j] >= 0
        r, h, x = ar[ok], eh[ok, j], thr[ok, j]
        add(r, b["E"] + h, np.ones(len(r), np.float32))
        add(r, b["Et"] + h, x)
        add(r, b["TE"] + h, Tf[ok])
        add(r, b["TEt"] + h, Tf[ok] * x)
        add(r, b["TEc"] + h, Tf[ok] * has[ok])
    for j in range(ah.shape[1]):
        ok = ah[:, j] >= 0
        add(ar[ok], b["TA"] + ah[ok, j], Tf[ok])
    X = sp.csr_matrix((np.concatenate(vv), (np.concatenate(rr), np.concatenate(cc))), shape=(n, P))
    return X, b


def logit_fit(X, y, w, off, clusters, lam=1.0, iters=25):
    """Weighted logistic regression with an offset (Newton steps, small ridge penalty) and
    match-clustered sandwich covariance."""
    P = X.shape[1]
    beta = np.zeros(P)
    Xt = X.T.tocsr()
    pen = np.full(P, lam); pen[0] = 0.0
    for _ in range(iters):
        mu = expit(off + X @ beta)
        Wt = w * mu * (1 - mu)
        H = (Xt.multiply(Wt[None, :]) @ X).toarray() + np.diag(pen)
        g = Xt @ (w * (y - mu)) - pen * beta
        step = np.linalg.solve(H, g)
        beta += step
        if np.abs(step).max() < 1e-5:
            break
    mu = expit(off + X @ beta)
    Hinv = np.linalg.pinv((Xt.multiply((w * mu * (1 - mu))[None, :]) @ X).toarray() + np.diag(pen))
    S = X.multiply((w * (y - mu))[:, None]).tocsr()
    cid, inv = np.unique(clusters, return_inverse=True)
    G = sp.csr_matrix((np.ones(len(inv)), (inv, np.arange(len(inv)))), shape=(len(cid), len(inv))) @ S
    meat = (G.T @ G).toarray() * len(cid) / max(len(cid) - 1, 1)
    return beta, Hinv @ meat @ Hinv


def pp(l0, lo):
    return 100 * (expit(l0 + lo) - expit(l0))


def fit_one(kind, name, rows, T, cov, d, ctx, args, rng):
    """Fit the counter model for one treatment and return one result row per enemy hero."""
    ctrl = np.flatnonzero(~T)
    w = d["w"][rows].astype(np.float64)
    keep = np.ones(len(rows), bool)
    if len(ctrl) > args.max_control:                                 # thin the non-buyers
        q = args.max_control / len(ctrl)
        drop = ctrl[rng.random(len(ctrl)) >= q]
        keep[drop] = False
        w[ctrl] /= q
    rows, T, cov, w = rows[keep], T[keep], cov[keep], w[keep]
    lut, nH = ctx["lut"], ctx["nH"]
    eh = np.where(d["eh"][rows] >= 0, lut[np.maximum(d["eh"][rows], 0)], -1)
    ah = np.where(d["ah"][rows] >= 0, lut[np.maximum(d["ah"][rows], 0)], -1)
    thr = np.clip(d["elead"][rows] / 1000.0, -5, 5)
    phase = np.digitize(d["X"][rows, 0], PHASE_EDGES)
    X, b = design(T, cov, lut[d["hero"][rows]], phase, eh, ah, thr, nH)
    beta, V = logit_fit(X, d["won"][rows].astype(np.float64), w, d["margin"][rows].astype(np.float64),
                        d["m"][rows], lam=args.ridge)
    base_p = expit(d["margin"][rows].astype(np.float64))
    out = []
    for h in range(nH):
        exposed = T & np.any(eh == h, axis=1)
        n_t = int(exposed.sum())
        if n_t < args.min_treated:
            continue
        c, e, g, a = b["TE"] + h, b["TEt"] + h, b["TEc"] + h, b["TA"] + h
        l0 = np.log(np.average(base_p[exposed], weights=w[exposed]) /
                    (1 - np.average(base_p[exposed], weights=w[exposed])))
        se_c = np.sqrt(V[c, c])
        row = {"kind": kind, "name": name, "enemy_hero": ctx["hero_name"].get(ctx["hero_ids"][h], str(ctx["hero_ids"][h])),
               "hero_id": int(ctx["hero_ids"][h]), "buys_vs_hero": n_t,
               "decisions_vs_hero": int(np.any(eh == h, axis=1).sum()),
               "win_prob_of_buyers": 100 * expit(l0),
               "logodds": beta[c], "se": se_c, "z": beta[c] / se_c,
               "effect_pp": pp(l0, beta[c]), "ci_lo_pp": pp(l0, beta[c] - 1.96 * se_c),
               "ci_hi_pp": pp(l0, beta[c] + 1.96 * se_c),
               "slope_logodds_per_1k": beta[e], "slope_z": beta[e] / np.sqrt(V[e, e])}
        for x in THREAT_POINTS:
            lo = beta[c] + x * beta[e]
            se = np.sqrt(V[c, c] + x * x * V[e, e] + 2 * x * V[c, e])
            tag = "avg" if x == 0 else (f"{-x:.0f}k_behind" if x < 0 else f"{x:.0f}k_ahead")
            row[f"effect_pp_{tag}"] = pp(l0, lo)
            row[f"z_{tag}"] = lo / se
        row["second_copy_change_pp"] = pp(l0, beta[c] + beta[g]) - pp(l0, beta[c])
        row["second_copy_z"] = beta[g] / np.sqrt(V[g, g])
        row["ally_placebo_pp"] = pp(l0, beta[a])
        row["ally_placebo_z"] = beta[a] / np.sqrt(V[a, a])
        out.append(row)
    return out


# ------------------------------------------------------------------ main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--splits", nargs="*", default=["train"])
    ap.add_argument("--days", type=int, default=None, help="only the first N days of those splits")
    ap.add_argument("--p-counter", type=float, default=1.0, help="share of counter purchases kept")
    ap.add_argument("--p-other", type=float, default=0.2, help="share of other purchases kept (weighted back up)")
    ap.add_argument("--max-control", type=int, default=1_500_000, help="non-buyer rows per fit")
    ap.add_argument("--min-treated", type=int, default=150, help="purchases vs a hero needed to report the pair")
    ap.add_argument("--placebo-items", type=int, default=30)
    ap.add_argument("--placebo-groups", type=int, default=20)
    ap.add_argument("--ridge", type=float, default=1.0)
    ap.add_argument("--rounds", type=int, default=600)
    ap.add_argument("--max-train", type=int, default=4_000_000, help="win-model rows per fold")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--refit", action="store_true", help="reuse data/cache/counter_value")
    args = ap.parse_args()
    t_start = time.time()
    os.makedirs(OUT, exist_ok=True)

    vocab, V = C.load_vocab()
    idx = {v["name"]: v["idx"] for v in vocab if v["name"]}
    iname = {v["idx"]: v["name"] for v in vocab}
    counter_items, groups, member = load_filters(idx)
    gnames = list(groups)
    is_counter = np.zeros(V, bool); is_counter[counter_items] = True
    with open(os.path.join(C.ROOT, "data", "assets", "heroes.json"), encoding="utf-8") as f:
        hero_name = {h["id"]: h["name"] for h in json.load(f)}

    cache = os.path.join(CACHE, "counter_value")
    if args.refit and os.path.isdir(cache):
        print("loading cached rows ...", flush=True)
        d = load_cache(cache)
    else:
        print(f"loading decisions from {', '.join(args.splits)} days ...", flush=True)
        d = load_rows(args, V, is_counter, [groups[g] for g in gnames])
        hero_ids = np.unique(np.concatenate([d["hero"], d["eh"].ravel(), d["ah"].ravel()]))
        print(f"  {len(d['y']):,} decisions, {len(np.unique(d['m'])):,} matches, {len(hero_ids)} heroes", flush=True)
        F, _ = baseline_features(d, hero_ids)
        print("fitting the win model (game state only, cross-fitted by match) ...", flush=True)
        d["margin"] = fit_baseline(F, d["won"], d["w"], d["m"], args.device, args.rounds, args.max_train)
        del F
        # recalibrate the cross-fitted scores (a + b * score) so their probabilities match the data
        Xc = sp.csr_matrix(np.column_stack([np.ones(len(d["margin"])), d["margin"]]))
        ab, _ = logit_fit(Xc, d["won"].astype(np.float64), d["w"].astype(np.float64),
                          np.zeros(len(d["margin"])), d["m"], lam=0.0)
        d["margin"] = (ab[0] + ab[1] * d["margin"]).astype(np.float32)
        print(f"  recalibrated: {ab[0]:+.3f} + {ab[1]:.3f} x score", flush=True)
        save_cache(d, cache)
    hero_ids = np.unique(np.concatenate([d["hero"], d["eh"].ravel(), d["ah"].ravel()]))
    lut = np.full(hero_ids.max() + 1, -1); lut[hero_ids] = np.arange(len(hero_ids))
    ctx = {"lut": lut, "nH": len(hero_ids), "hero_ids": hero_ids, "hero_name": hero_name}

    q = baseline_quality(d["margin"], d["won"], d["w"], d["X"][:, 0])
    q.to_csv(os.path.join(OUT, "baseline_quality.csv"), index=False)
    print(f"  win model: log-loss {q.log_loss[0]:.4f} (no model {q.log_loss_no_model[0]:.4f}), "
          f"AUC {q.auc[0]:.3f}", flush=True)
    early = q[q.what == "3-10 min"].auc
    if len(early) and early.iloc[0] > 0.85:
        raise SystemExit(f"The win model is too good in the first 10 minutes (AUC {early.iloc[0]:.2f}): some "
                         "feature leaks the result. Run scripts/fix_buildings.py first.")

    # placebo items: the most bought items that are in none of the counter filters
    counts = np.bincount(d["y"], weights=d["w"], minlength=V)
    others = [i for i in np.argsort(-counts) if i > 0 and not is_counter[i] and counts[i] > 0]
    placebo = others[:args.placebo_items]
    rng = np.random.default_rng(7)
    placebo_groups = []
    pool = others[:max(args.placebo_items * 2, 40)]
    for g in range(args.placebo_groups):
        placebo_groups.append(sorted(rng.choice(pool, size=int(rng.integers(3, 6)), replace=False).tolist()))

    own, ally, y = d["own"].tocsc(), d["ally"].tocsc(), d["y"].astype(int)   # column access
    jobs = [("item", i) for i in counter_items] + [("filter", g) for g in gnames] + \
           [("placebo_item", i) for i in placebo] + [("placebo_group", g) for g in range(len(placebo_groups))]
    results = []
    for k, (kind, key) in enumerate(jobs):
        t0 = time.time()
        if kind in ("item", "placebo_item"):
            ownc = np.asarray(own[:, key].todense()).ravel() > 0
            rows = np.flatnonzero(~ownc)
            T = y[rows] == key
            cov = np.asarray(ally[:, key].todense()).ravel()[rows].astype(int)
            name = iname[key]
        elif kind == "filter":
            j = gnames.index(key)
            rows = np.flatnonzero(d["own_g"][:, j] == 0)
            T = np.isin(y[rows], groups[key])
            cov = d["ally_g"][rows, j].astype(int)
            name = key
        else:
            cols = placebo_groups[key]
            ownc = np.asarray(own[:, cols].sum(1)).ravel() > 0
            rows = np.flatnonzero(~ownc)
            T = np.isin(y[rows], cols)
            cov = np.minimum(np.asarray(ally[:, cols].max(1).todense()).ravel()[rows], 5).astype(int)
            name = "random: " + ", ".join(iname[i] for i in cols)
        if T.sum() < args.min_treated:
            continue
        res = fit_one(kind, name, rows, T, cov, d, ctx, args, np.random.default_rng(k))
        if kind in ("item", "placebo_item"):
            for r in res:
                r["item_idx"] = int(key)
                r["filters"] = "; ".join(member.get(key, []))
        results += res
        print(f"  [{k + 1}/{len(jobs)}] {kind:13s} {name[:40]:40s} {int(T.sum()):>8,} buys, "
              f"{len(res):3d} heroes ({time.time() - t0:.0f}s)", flush=True)

    df = pd.DataFrame(results)
    # how wide are the "counter values" of items that are not counters? -> scale z before testing
    pl = df[df.kind.str.startswith("placebo")]
    mad = lambda z: 1.4826 * np.median(np.abs(z - np.median(z)))
    sd_null = max(1.0, mad(pl.z)) if len(pl) > 20 else 1.0
    df["z_adj"] = df.z / sd_null
    df["p_adj"] = 2 * norm.sf(np.abs(df.z_adj))
    df["q"] = np.nan
    for kind in ("item", "filter"):
        s = df.kind == kind
        p = df.loc[s, "p_adj"].to_numpy()
        o = np.argsort(p)
        bh = p[o] * len(p) / np.arange(1, len(p) + 1)
        bh = np.minimum.accumulate(bh[::-1])[::-1]
        qq = np.empty_like(p); qq[o] = np.minimum(bh, 1)
        df.loc[s, "q"] = qq
    df = df.sort_values(["kind", "z_adj"], ascending=[True, False])
    df.to_csv(os.path.join(OUT, "pairs.csv"), index=False)

    # ---------------- summary
    L = []
    L.append(f"Counter value ({', '.join(args.splits)} days{'' if not args.days else f', first {args.days}'}): "
             f"{len(d['y']):,} decisions from 5 min on, {len(np.unique(d['m'])):,} matches\n")
    L.append(f"Win model from game state: log-loss {q.log_loss[0]:.4f} vs {q.log_loss_no_model[0]:.4f} "
             f"without a model, AUC {q.auc[0]:.3f}. Calibration by decile in baseline_quality.csv.\n")
    for kind in ("item", "filter", "placebo_item", "placebo_group"):
        s = df[df.kind == kind]
        if len(s):
            L.append(f"{kind:14s}: {len(s):5d} (treatment, enemy hero) pairs; |z| > 2 in "
                     f"{100 * (s.z.abs() > 2).mean():.1f}% (5% expected from noise); ally-placebo |z| > 2 in "
                     f"{100 * (s.ally_placebo_z.abs() > 2).mean():.1f}%")
    L.append(f"\nSpread of placebo z (robust SD): {sd_null:.2f}. Counter z-scores are divided by this before "
             f"testing (z_adj); q = Benjamini-Hochberg false discovery rate within items / within filters.\n")
    for kind, title in (("item", "Strongest item counters"), ("filter", "Strongest filter counters")):
        s = df[(df.kind == kind) & (df.q < 0.05)].sort_values("effect_pp", ascending=False)
        L.append(f"{title} (q < 0.05): {len(s)} pairs, {int((s.effect_pp > 0).sum())} helping, "
                 f"{int((s.effect_pp < 0).sum())} hurting")
        cols = ["name", "enemy_hero", "buys_vs_hero", "effect_pp", "ci_lo_pp", "ci_hi_pp",
                "effect_pp_3k_behind", "effect_pp_3k_ahead", "second_copy_change_pp", "ally_placebo_pp"]
        L.append(s[cols].head(30).to_string(index=False, float_format=lambda v: f"{v:.2f}"))
        L.append("")
    s = df[(df.kind == "item") & (df.slope_z > 3)].sort_values("slope_z", ascending=False)
    L.append(f"Item counters whose value grows with the enemy hero's soul lead (slope z > 3): {len(s)}")
    L.append(s[["name", "enemy_hero", "effect_pp_3k_behind", "effect_pp_avg", "effect_pp_3k_ahead",
                "slope_z"]].head(20).to_string(index=False, float_format=lambda v: f"{v:.2f}"))
    L.append(f"\nDone in {(time.time() - t_start) / 60:.0f} min.")
    with open(os.path.join(OUT, "summary.txt"), "w", encoding="utf-8") as f:
        f.write("\n".join(L))
    print("\n".join(L))


if __name__ == "__main__":
    main()
