"""
Phase 4a: baseline recommenders. Every real model has to beat these.

    python scripts/baselines.py                 # train on 'train', report on 'val' and 'test'
    python scripts/baselines.py --eval test

  popular          the items bought most often overall
  hero_popular     the items this hero buys most often
  hero_time        the items this hero buys most often at this point in the game (3-minute buckets)
  markov           the item this hero most often buys right after the item they just bought
                   (Markov chain), backed off to hero_time when there is little data

All counts come from the training days only. Results go to results/ (see common.py).
"""

import argparse

import numpy as np

import common as C

TIME_BUCKET_S = 180
N_BUCKETS = 15            # 0-3 min, 3-6 min, ..., 42+ min
SMOOTH = 5.0              # how many examples a specific count needs before it outweighs the backoff


def bucket(time_s):
    return np.minimum(np.asarray(time_s) // TIME_BUCKET_S, N_BUCKETS - 1).astype(np.int64)


def fit(table, V):
    hero = table.column("hero_id").to_numpy()
    label = table.column("label_idx").to_numpy()
    tb = bucket(table.column("time_s").to_numpy())
    last = C.last_item(table.column("history"))
    H, B = C.N_HEROES, N_BUCKETS
    counts = {
        "popular": np.bincount(label, minlength=V).astype(np.float64),
        "hero_popular": np.zeros((H, V)), "hero_time": np.zeros((H, B, V)),
        "markov": np.zeros((H, V, V)),
    }
    np.add.at(counts["hero_popular"], (hero, label), 1)
    np.add.at(counts["hero_time"], (hero, tb, label), 1)
    np.add.at(counts["markov"], (hero, last, label), 1)
    return counts


def normalize(c):
    s = c.sum(axis=-1, keepdims=True)
    return np.divide(c, s, out=np.zeros_like(c), where=s > 0), s


def scorers(counts):
    p_pop, _ = normalize(counts["popular"])
    p_hero, n_hero = normalize(counts["hero_popular"])
    p_ht, n_ht = normalize(counts["hero_time"])
    p_mk, n_mk = normalize(counts["markov"])
    # back-off: blend each specific estimate with the more general one, weighted by data volume
    hero_b = (n_hero * p_hero + SMOOTH * p_pop) / (n_hero + SMOOTH)
    ht_b = (n_ht * p_ht + SMOOTH * hero_b[:, None, :]) / (n_ht + SMOOTH)

    def popular(t):
        return np.broadcast_to(p_pop, (t.num_rows, len(p_pop))).copy()

    def hero_popular(t):
        return hero_b[t.column("hero_id").to_numpy()]

    def hero_time(t):
        return ht_b[t.column("hero_id").to_numpy(), bucket(t.column("time_s").to_numpy())]

    def markov(t):
        h = t.column("hero_id").to_numpy()
        last = C.last_item(t.column("history"))
        backoff = ht_b[h, bucket(t.column("time_s").to_numpy())]
        n = n_mk[h, last]
        return (n * p_mk[h, last] + SMOOTH * backoff) / (n + SMOOTH)

    return {"popular": popular, "hero_popular": hero_popular, "hero_time": hero_time, "markov": markov}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--eval", nargs="*", default=["val", "test"])
    ap.add_argument("--max-eval-rows", type=int, default=None,
                    help="evaluate on a random sample of this many rows (default: all)")
    args = ap.parse_args()
    vocab, V = C.load_vocab()

    cols = ["hero_id", "time_s", "label_idx", "history", "own_items"]
    print("loading training examples ...", flush=True)
    train = C.load("train", cols)
    print(f"  {train.num_rows:,} training examples; counting ...", flush=True)
    counts = fit(train, V)
    del train
    fns = scorers(counts)
    for split in args.eval:
        for name, fn in fns.items():
            m = C.evaluate_split(fn, split, cols, V, max_rows=args.max_eval_rows)
            C.print_results(name, split, m)
            C.save_results(name, split, m)


if __name__ == "__main__":
    main()
