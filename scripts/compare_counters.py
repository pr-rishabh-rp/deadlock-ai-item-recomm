"""
Do the models use the enemy team? Compares Transformer variants on the test days, focusing on
counter items rather than overall accuracy.

    python scripts/compare_counters.py
    python scripts/compare_counters.py --models transformer transformer_noenemy transformer_blind

Needs the trained models in models/ and, for the reactive-item split, results/counters/item_profile.csv
(from analyze_counters.py). Writes to results/counters/:
  model_items.csv        Recall@3 per item for each model, and the gain from seeing the enemy
  model_groups.txt       Recall@3 on counter items vs build items, per model
  model_build_curve.csv  by enemy spirit build: how often spirit / bullet defence is actually bought
                         vs the probability each model gives it (does the model follow the enemy build?)
  model_threat_curve.csv for key counters (Metal Skin vs Haze, ...): actual vs predicted chance of
                         buying the counter by how fed that enemy is right now (needs rebuilt examples)
"""

import argparse
import json
import os

import numpy as np
import pandas as pd
import torch

import common as C
import seq_data as D
import train_seq as T
from analyze_counters import GROUPS, THREAT_PAIRS, THREAT_EDGES, THREAT_LABELS

OUT = os.path.join(C.RESULTS, "counters")
BUCKETS = ["most gun-heavy", "gun", "mixed", "spirit", "most spirit-heavy"]


def load_model(name, V, dev):
    path = os.path.join(C.MODELS, f"{name}.pt")
    ck = torch.load(path, map_location=dev)
    m = T.build(name, V, ck["n_scal"]).to(dev)
    missing, unexpected = m.load_state_dict(ck["state"], strict=False)
    if unexpected or any(k != "keep" for k in missing):  # 'keep' is new; older files lack it
        raise SystemExit(f"{path} does not match model {name}: {missing} {unexpected}")
    return m.eval()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="*", default=["transformer", "transformer_noenemy", "transformer_blind",
                                                     "transformer_threat", "transformer_threat_noenemy"])
    ap.add_argument("--rows-per-day", type=int, default=None, help="sample of each test day (default: all)")
    ap.add_argument("--batch", type=int, default=512)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()
    vocab, V = C.load_vocab()
    dev = torch.device(args.device)
    names = [m for m in args.models if os.path.exists(os.path.join(C.MODELS, f"{m}.pt"))]
    if len(names) < 2:
        raise SystemExit(f"need at least two trained models in models/ (found {names})")
    models = {n: load_model(n, V, dev) for n in names}
    print("comparing:", ", ".join(names), flush=True)

    idx = {v["name"]: v["idx"] for v in vocab if v["name"]}
    cost = torch.zeros(V, device=dev); spirit = torch.zeros(V, device=dev)
    for v in vocab:
        cost[v["idx"]] = v["cost"] or 0
        spirit[v["idx"]] = float(v["slot"] == "spirit")
    groups = {g: torch.tensor([idx[x] for x in items if x in idx], device=dev) for g, items in GROUPS.items()}

    with open(os.path.join(C.ROOT, "data", "assets", "heroes.json"), encoding="utf-8") as f:
        hid = {h["name"]: h["id"] for h in json.load(f)}
    pairs = [(it, foe, idx[it], hid[foe]) for it, foe in THREAT_PAIRS if it in idx and foe in hid]
    # running sums per (pair, souls bucket, phase): decisions, actual buys, predicted prob per model
    phase_names = [p[2] for p in C.PHASES]
    tsum = np.zeros((len(pairs), len(THREAT_LABELS), len(phase_names), 2 + len(names)))
    rec = {k: [] for k in ["label", "time", "share"] + [f"rank_{n}" for n in names]
           + [f"p_{g}_{n}" for g in groups for n in names]}
    use_bf16 = dev.type == "cuda" and torch.cuda.is_bf16_supported()
    rng = np.random.default_rng(0)
    for day in D.prefetch_days(C.split_files("test"), max_rows=args.rows_per_day, seed=7):
        for b in D.batches(day, args.batch, False, rng, dev):
            flat, off = b["enemy"]                      # enemy team's items -> spirit share of their souls
            counts = torch.diff(torch.cat([off, torch.tensor([len(flat)], device=dev)]))
            rows = torch.repeat_interleave(torch.arange(len(off), device=dev), counts)
            tot = torch.zeros(len(off), device=dev).index_add_(0, rows, cost[flat])
            spi = torch.zeros(len(off), device=dev).index_add_(0, rows, cost[flat] * spirit[flat])
            share = torch.where(tot >= 6000, spi / tot.clamp(min=1), torch.full_like(tot, float("nan")))
            rec["label"].append(b["label"].cpu().numpy()); rec["time"].append(b["time_s"])
            rec["share"].append(share.cpu().numpy())
            # each enemy's souls vs the lobby average (needs rebuilt examples; else skipped)
            lead = None
            if day["has_threat"]:
                es = torch.expm1(b["enemy_num"][:, :, 0]); al = torch.expm1(b["ally_num"][:, :, 0])
                me = torch.expm1(b["scal"][:, D.SCALARS.index("souls")])
                lobby = (es.sum(1) + al.sum(1) + me) / 12
                lead_all = (es - lobby[:, None]).cpu().numpy()
                eh = b["enemy_h"].cpu().numpy()
                ph = np.searchsorted([p[1] for p in C.PHASES], b["time_s"], side="right")
                lab = b["label"].cpu().numpy()
                lead = []
                for pi, (_, _, item_idx, h) in enumerate(pairs):
                    at = eh == h
                    rows_ = np.flatnonzero(at.any(1))
                    lv = (lead_all * at).sum(1)[rows_]
                    bk = np.digitize(lv, THREAT_EDGES[1:-1])
                    lead.append((pi, rows_, bk, ph[rows_], lab[rows_] == item_idx, item_idx))
            for n_i, (n, m) in enumerate(models.items()):
                with torch.no_grad(), torch.autocast(dev.type, dtype=torch.bfloat16, enabled=use_bf16):
                    logits = m(b).float()
                rec[f"rank_{n}"].append(_ranks(logits.clone(), b))
                p = torch.softmax(logits, dim=1)
                for g, cols in groups.items():
                    rec[f"p_{g}_{n}"].append(p[:, cols].sum(1).cpu().numpy())
                if lead is not None:
                    pn = p.cpu().numpy()
                    for pi, rows_, bk, ph_, act, item_idx in lead:
                        np.add.at(tsum[pi, :, :, 2 + n_i], (bk, ph_), pn[rows_, item_idx])
                        if n_i == 0:
                            np.add.at(tsum[pi, :, :, 0], (bk, ph_), 1)
                            np.add.at(tsum[pi, :, :, 1], (bk, ph_), act)
    r = {k: np.concatenate(v) for k, v in rec.items()}
    n_ex = len(r["label"])
    print(f"{n_ex:,} test decisions", flush=True)

    # ---------------- Recall@3 per item
    name = {v["idx"]: (v["name"] or str(v["id"])) for v in vocab}
    df = pd.DataFrame({"label": r["label"], **{f"hit_{n}": r[f"rank_{n}"] <= 3 for n in names}})
    per_item = df.groupby("label").agg(decisions=("label", "size"), **{f"recall3_{n}": (f"hit_{n}", "mean") for n in names})
    per_item.insert(0, "item", per_item.index.map(name))
    base = names[0]
    for n in names[1:]:
        per_item[f"gain_{base}_vs_{n}"] = per_item[f"recall3_{base}"] - per_item[f"recall3_{n}"]
    prof_path = os.path.join(OUT, "item_profile.csv")
    lines = [f"test decisions: {n_ex:,}", ""]
    if os.path.exists(prof_path):
        prof = pd.read_csv(prof_path)
        reactive = set(prof[(prof.strongest_rate_ratio.fillna(1) >= 1.25) | (prof.spirit_build_ratio >= 1.25)
                            | (prof.spirit_build_ratio <= 0.8)].item)
        per_item["reactive_item"] = per_item.item.isin(reactive)
        is_r = pd.Series(r["label"]).map(name).isin(reactive).to_numpy()
        lines.append(f"decisions whose item is a counter/reactive item: {is_r.mean():.1%}")
        for n in names:
            h = r[f"rank_{n}"] <= 3
            lines.append(f"  {n:22s} Recall@3: reactive items {h[is_r].mean():.4f} | build items "
                         f"{h[~is_r].mean():.4f} | all {h.mean():.4f}")
    per_item.sort_values("decisions", ascending=False).to_csv(os.path.join(OUT, "model_items.csv"), index=False)
    for n in names[1:]:
        col = f"gain_{base}_vs_{n}"
        big = per_item[per_item.decisions >= 500].sort_values(col, ascending=False)
        lines += ["", f"items where seeing the enemy helps most ({base} vs {n}, Recall@3 gain):",
                  big.head(12)[["item", "decisions", f"recall3_{base}", f"recall3_{n}", col]]
                  .to_string(index=False, float_format=lambda x: f"{x:.3f}")]

    # ---------------- does the predicted chance follow the enemy build?
    # standardized to the same mix of game phases in every bucket (builds change over a game)
    ok = np.isfinite(r["share"])
    q = pd.qcut(r["share"][ok], 5, labels=BUCKETS)
    phase = C.phase_of(r["time"][ok])
    w = pd.Series(phase).value_counts(normalize=True)
    curve = []
    for g, cols in groups.items():
        actual = np.isin(r["label"], cols.cpu().numpy())[ok]
        d = pd.DataFrame({"bucket": q, "phase": phase, "actual": actual,
                          **{n: r[f"p_{g}_{n}"][ok] for n in names}})
        by = d.groupby(["bucket", "phase"], observed=True).mean()
        for bkt in BUCKETS:
            sub = by.loc[bkt]
            ww = w.reindex(sub.index).fillna(0)
            avg = (sub.mul(ww, axis=0).sum() / ww.sum())
            curve.append({"group": g, "enemy_build": bkt, "actual_rate": avg["actual"],
                          **{f"predicted_{n}": avg[n] for n in names}})
    curve = pd.DataFrame(curve)
    curve.to_csv(os.path.join(OUT, "model_build_curve.csv"), index=False)

    # ---------------- does the predicted chance follow how fed the enemy hero is?
    threat_rows = []
    if tsum[..., 0].sum() > 0:
        for pi, (item, foe, _, _) in enumerate(pairs):
            cnt = tsum[pi, :, :, 0]
            wph = cnt.sum(0) / max(cnt.sum(), 1)           # same phase mix in every bucket
            for k, lab in enumerate(THREAT_LABELS):
                c = cnt[k]
                if c.sum() < 100:
                    continue
                ok_ = c > 0
                ww = wph[ok_] / wph[ok_].sum()
                row = {"item": item, "enemy_hero": foe, "enemy_souls_vs_lobby": lab, "decisions": int(c.sum()),
                       "actual_rate": float((tsum[pi, k, ok_, 1] / c[ok_] * ww).sum())}
                for n_i, n in enumerate(names):
                    row[f"predicted_{n}"] = float((tsum[pi, k, ok_, 2 + n_i] / c[ok_] * ww).sum())
                threat_rows.append(row)
    threat = pd.DataFrame(threat_rows)
    if len(threat):
        threat.to_csv(os.path.join(OUT, "model_threat_curve.csv"), index=False)
    lines += ["", "share of decisions buying each group, actual vs predicted, by enemy team build "
              "(same mix of game phases in every row):",
              curve.to_string(index=False, float_format=lambda x: f"{x:.4f}")]
    if len(threat):
        lines += ["", "chance that a decision buys the counter, actual vs predicted, by how fed that enemy "
                  "hero is right now (souls vs lobby average; same mix of game phases):",
                  threat.to_string(index=False, float_format=lambda x: f"{x:.4f}")]
    with open(os.path.join(OUT, "model_groups.txt"), "w", encoding="utf-8") as f:
        f.write("\n".join(lines))
    print("\n".join(lines))


def _ranks(logits, b):
    logits[:, 0] = -np.inf
    flat, off = b["own"]
    counts = torch.diff(torch.cat([off, torch.tensor([len(flat)], device=off.device)]))
    rows = torch.repeat_interleave(torch.arange(len(off), device=off.device), counts)
    logits[rows, flat] = -np.inf
    true = logits.gather(1, b["label"][:, None])
    return ((logits > true).sum(1) + 1).cpu().numpy()


if __name__ == "__main__":
    main()
