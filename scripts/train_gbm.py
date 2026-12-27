"""
Phase 4b: gradient-boosted trees (XGBoost) for next-item recommendation.

    python scripts/train_gbm.py                          # defaults below; uses the GPU if available
    python scripts/train_gbm.py --train-rows 4000000 --rounds 600
    python scripts/train_gbm.py --device cpu --train-rows 500000   # no GPU: train on fewer rows

Features (see common.tree_features): owned items, ally and enemy item counts, the previous
purchase, buyer / ally / enemy heroes, and the game-state numbers (souls, gaps, objectives...).
It is a multi-class model: one output per item, trained to predict the item actually bought.

Saves models/gbm.ubj (+ models/gbm_classes.json), results/gbm_<split>.json and
results/gbm_feature_importance.csv.
"""

import argparse
import csv
import json
import os
import time

import numpy as np
import xgboost as xgb

import common as C


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train-rows", type=int, default=2_000_000, help="random sample of training examples")
    ap.add_argument("--val-rows", type=int, default=200_000, help="validation sample for early stopping")
    ap.add_argument("--eval-rows", type=int, default=None, help="sample of val/test to report on (default: all)")
    ap.add_argument("--rounds", type=int, default=400)
    ap.add_argument("--depth", type=int, default=8)
    ap.add_argument("--eta", type=float, default=0.1)
    ap.add_argument("--device", default="cuda", help="cuda (GPU) or cpu; falls back to cpu without a GPU")
    ap.add_argument("--eval", nargs="*", default=["val", "test"])
    args = ap.parse_args()
    vocab, V = C.load_vocab()
    cols = ["label_idx"] + C.FEATURE_COLUMNS

    t0 = time.time()
    print(f"loading {args.train_rows:,} training and {args.val_rows:,} validation examples ...", flush=True)
    tr = C.load("train", cols, max_rows=args.train_rows, seed=0)
    va = C.load("val", cols, max_rows=args.val_rows, seed=0)

    # items that appear as labels in training become the model's classes
    classes = np.unique(tr.column("label_idx").to_numpy())
    cls_of = np.full(V, -1, dtype=np.int64)
    cls_of[classes] = np.arange(len(classes))
    y_tr = cls_of[tr.column("label_idx").to_numpy()]
    y_va = cls_of[va.column("label_idx").to_numpy()]
    keep_va = y_va >= 0  # drop validation rows whose item never appears in training

    X_tr = C.tree_features(tr, V)
    X_va = C.tree_features(va, V)[keep_va]
    print(f"  features: {X_tr.shape[1]:,} columns, {X_tr.nnz / X_tr.shape[0]:.0f} non-zero per row; "
          f"{len(classes)} item classes ({time.time() - t0:.0f}s)", flush=True)
    del tr, va

    d_tr = xgb.QuantileDMatrix(X_tr, label=y_tr, max_bin=128)
    d_va = xgb.QuantileDMatrix(X_va, label=y_va[keep_va], ref=d_tr, max_bin=128)
    params = {
        "objective": "multi:softprob", "num_class": len(classes),
        "tree_method": "hist", "device": args.device, "max_depth": args.depth, "eta": args.eta,
        "subsample": 0.8, "colsample_bytree": 0.6, "min_child_weight": 5, "max_bin": 128,
        "eval_metric": ["mlogloss", "merror"],
    }
    print(f"training (up to {args.rounds} rounds, stops early when validation stops improving) ...", flush=True)
    t1 = time.time()
    booster = xgb.train(params, d_tr, num_boost_round=args.rounds, evals=[(d_va, "val")],
                        early_stopping_rounds=20, verbose_eval=10)
    print(f"  trained in {(time.time() - t1) / 60:.1f} min; best round {booster.best_iteration}", flush=True)
    del d_tr, d_va, X_tr, X_va

    os.makedirs(C.MODELS, exist_ok=True)
    booster.save_model(os.path.join(C.MODELS, "gbm.ubj"))
    with open(os.path.join(C.MODELS, "gbm_classes.json"), "w") as f:
        json.dump(classes.tolist(), f)

    # feature importance (total gain), with readable names
    names = C.feature_names(vocab)
    gain = booster.get_score(importance_type="total_gain")
    rows = sorted(((names[int(k[1:])], v) for k, v in gain.items()), key=lambda x: -x[1])
    os.makedirs(C.RESULTS, exist_ok=True)
    with open(os.path.join(C.RESULTS, "gbm_feature_importance.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["feature", "total_gain"])
        w.writerows(rows)
    print("  most important features:", ", ".join(n for n, _ in rows[:10]))

    best = (0, booster.best_iteration + 1)

    def score(sub):
        p = booster.predict(xgb.DMatrix(C.tree_features(sub, V)), iteration_range=best)
        out = np.full((sub.num_rows, V), -np.inf, dtype=np.float32)
        out[:, classes] = p
        return out

    info = {"train_rows": args.train_rows, "rounds": booster.best_iteration + 1,
            "depth": args.depth, "eta": args.eta, "classes": int(len(classes))}
    for split in args.eval:
        m = C.evaluate_split(score, split, cols, V, max_rows=args.eval_rows, chunk=50_000)
        C.print_results("gbm", split, m)
        C.save_results("gbm", split, m, info)


if __name__ == "__main__":
    main()
