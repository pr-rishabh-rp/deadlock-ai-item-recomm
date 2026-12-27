"""
Data loading for the neural models (GRU, Transformer).

Instead of feeding 38 million separate examples, each player's purchases in a match become ONE
sequence. Every purchase decision in that sequence is a prediction target: the model reads the
items bought so far and, at each decision point, predicts the next one (with that moment's game
state as context). This is how sequential recommenders like GRU4Rec and Dallmann et al. train.

Days are read one at a time from data/examples (a background thread loads the next day while the
GPU trains on the current one), so memory stays low.
"""

import queue
import threading

import numpy as np
import pyarrow.parquet as pq
import torch

import common as C

CONTEXT_COLUMNS = ["match_id", "player_slot", "time_s", "buy_order", "label_idx", "hero_id",
                   "history", "own_items", "ally_heroes", "ally_items", "enemy_heroes",
                   "enemy_items"] + [c for c in C.SCALARS if c != "time_s"]
SCALARS = C.SCALARS  # includes time_s
THREAT_ALLY = ["ally_souls_each", "ally_level_each", "ally_kills_each", "ally_deaths_each"]
THREAT_ENEMY = ["enemy_souls_each", "enemy_level_each", "enemy_kills_each", "enemy_deaths_each",
                "enemy_kills_on_me"]
LOG_SCALE = {"souls", "unspent_souls", "inventory_value", "damage_dealt", "damage_taken",
             "bullet_damage_taken", "ability_damage_taken", "team_souls", "enemy_souls"}


def ranges(starts, ends):
    """Concatenate np.arange(s, e) for every (s, e) pair, without a Python loop."""
    starts = np.asarray(starts, dtype=np.int64)
    lens = np.asarray(ends, dtype=np.int64) - starts
    total = int(lens.sum())
    if total == 0:
        return np.zeros(0, dtype=np.int64)
    within = np.arange(total) - np.repeat(np.cumsum(lens) - lens, lens)
    return np.repeat(starts, lens) + within


def _offsets(col):
    col = col.combine_chunks()
    return col, np.asarray(col.offsets)


def load_day(path, max_rows=None, seed=0):
    """Read one day of examples and regroup them into per-player purchase sequences."""
    names = set(pq.ParquetFile(path).schema_arrow.names)
    has_threat = all(c in names for c in THREAT_ALLY + THREAT_ENEMY)
    t = pq.read_table(path, columns=CONTEXT_COLUMNS + (THREAT_ALLY + THREAT_ENEMY if has_threat else []))
    if max_rows and t.num_rows > max_rows:  # keep whole sequences: sample matches
        mids = np.unique(t.column("match_id").to_numpy())
        rng = np.random.default_rng(seed)
        frac = max_rows / t.num_rows
        keep_m = mids[rng.random(len(mids)) < frac]
        mask = np.isin(t.column("match_id").to_numpy(), keep_m)
        t = t.filter(mask)
    match = t.column("match_id").to_numpy()
    slot = t.column("player_slot").to_numpy()
    tm = t.column("time_s").to_numpy()
    order = t.column("buy_order").to_numpy()
    srt = np.lexsort((order, tm, slot, match))          # group by player, then in time order
    t = t.take(srt)
    match, slot, tm = match[srt], slot[srt], tm[srt]
    key = match * 16 + slot
    new = np.r_[True, key[1:] != key[:-1]]
    seq_of_ex = np.cumsum(new) - 1                         # which sequence each example belongs to
    n_seq = int(seq_of_ex[-1]) + 1
    ex_start = np.flatnonzero(new)
    ex_end = np.r_[ex_start[1:], len(key)]

    hist, hoff = _offsets(t.column("history"))
    hist_vals = hist.flatten().to_numpy(zero_copy_only=False).astype(np.int16)
    hist_len = np.diff(hoff)
    label = t.column("label_idx").to_numpy().astype(np.int64)

    # full sequence = last example's history + its label
    last = ex_end - 1
    seq_len = hist_len[last] + 1
    seq_off = np.r_[0, np.cumsum(seq_len)]
    seq_items = np.empty(seq_off[-1], dtype=np.int16)
    src = ranges(hoff[last], hoff[last] + hist_len[last])
    dst = ranges(seq_off[:-1], seq_off[:-1] + hist_len[last])
    seq_items[dst] = hist_vals[src]
    seq_items[seq_off[1:] - 1] = label[last]
    pos = hist_len                                            # each label sits at index len(history)
    ok = seq_items[seq_off[seq_of_ex] + pos] == label        # consistency check

    def nested(colname, per):
        col = t.column(colname).combine_chunks()
        inner = col.flatten()
        vals = inner.flatten().to_numpy(zero_copy_only=False).astype(np.int16)
        lens = np.diff(np.asarray(inner.offsets)).astype(np.int16).reshape(-1, per)
        return vals, lens

    own, ooff = _offsets(t.column("own_items"))
    scal = np.column_stack([t.column(c).to_numpy(zero_copy_only=False).astype(np.float32) for c in SCALARS])
    for j, c in enumerate(SCALARS):
        if c in LOG_SCALE:
            scal[:, j] = np.sign(scal[:, j]) * np.log1p(np.abs(scal[:, j]))
    scal = np.nan_to_num(scal, nan=0.0)
    def per_player(cols, P):
        """fixed-size per-player numbers -> [n, P, len(cols)] (souls on a log scale)."""
        if not has_threat:
            return np.zeros((t.num_rows, P, len(cols)), np.float32)
        out = np.stack([np.asarray(t.column(c).combine_chunks().flatten().to_numpy(zero_copy_only=False),
                                   dtype=np.float32).reshape(-1, P) for c in cols], axis=2)
        out[:, :, 0] = np.log1p(np.maximum(out[:, :, 0], 0))
        return out

    ally_v, ally_l = nested("ally_items", 5)
    enemy_v, enemy_l = nested("enemy_items", 6)
    return {
        "n_seq": n_seq, "seq_off": seq_off, "seq_items": seq_items,
        "ex_start": ex_start, "ex_end": ex_end, "ex_pos": pos.astype(np.int64), "label": label,
        "ok": ok, "time_s": tm.astype(np.int64),
        "hero": t.column("hero_id").to_numpy().astype(np.int64),
        "ally_h": np.stack(t.column("ally_heroes").to_numpy(zero_copy_only=False)).astype(np.int64),
        "enemy_h": np.stack(t.column("enemy_heroes").to_numpy(zero_copy_only=False)).astype(np.int64),
        "own_vals": own.flatten().to_numpy(zero_copy_only=False).astype(np.int64), "own_off": ooff,
        "ally_vals": ally_v, "ally_len": ally_l, "enemy_vals": enemy_v, "enemy_len": enemy_l,
        "scal": scal,
        "ally_num": per_player(THREAT_ALLY, 5), "enemy_num": per_player(THREAT_ENEMY, 6),
        "has_threat": has_threat,
    }


def _player_offsets(lens):
    """per-example, per-player item counts -> start offset of each example's block."""
    per_ex = lens.sum(axis=1).astype(np.int64)
    return np.r_[0, np.cumsum(per_ex)]


def batches(day, batch_seqs, shuffle, rng, device, max_items=48):
    """Yield training/eval batches of whole sequences as torch tensors."""
    order = rng.permutation(day["n_seq"]) if shuffle else np.arange(day["n_seq"])
    ally_off = _player_offsets(day["ally_len"])
    enemy_off = _player_offsets(day["enemy_len"])
    for b0 in range(0, len(order), batch_seqs):
        S = order[b0:b0 + batch_seqs]
        # padded item sequences [B, L]
        lens = day["seq_off"][S + 1] - day["seq_off"][S]
        L = int(lens.max())
        items = np.zeros((len(S), L), dtype=np.int64)
        r_idx = np.repeat(np.arange(len(S)), lens)
        c_idx = np.arange(lens.sum()) - np.repeat(np.cumsum(lens) - lens, lens)
        items[r_idx, c_idx] = day["seq_items"][ranges(day["seq_off"][S], day["seq_off"][S + 1])]
        # examples (decision points) of these sequences
        ex = ranges(day["ex_start"][S], day["ex_end"][S])
        row = np.repeat(np.arange(len(S)), day["ex_end"][S] - day["ex_start"][S])
        keep = day["ok"][ex]
        ex, row = ex[keep], row[keep]

        def bag(vals, off_start, off_end):
            flat = vals[ranges(off_start, off_end)].astype(np.int64)
            return (torch.as_tensor(flat, device=device),
                    torch.as_tensor(np.r_[0, np.cumsum(off_end - off_start)[:-1]], device=device))

        own = bag(day["own_vals"], day["own_off"][ex], day["own_off"][ex + 1])
        ally = bag(day["ally_vals"], ally_off[ex], ally_off[ex + 1])
        enemy = bag(day["enemy_vals"], enemy_off[ex], enemy_off[ex + 1])
        yield {
            "items": torch.as_tensor(items, device=device),
            "row": torch.as_tensor(row, device=device),
            "pos": torch.as_tensor(day["ex_pos"][ex], device=device),
            "label": torch.as_tensor(day["label"][ex], device=device),
            "hero": torch.as_tensor(day["hero"][ex], device=device),
            "ally_h": torch.as_tensor(day["ally_h"][ex], device=device),
            "enemy_h": torch.as_tensor(day["enemy_h"][ex], device=device),
            "scal": torch.as_tensor(day["scal"][ex], device=device),
            "own": own, "ally": ally, "enemy": enemy,
            "time_s": day["time_s"][ex],
            # per-player item lists (for the Transformer): index arrays into the bags
            "ally_len": torch.as_tensor(day["ally_len"][ex].astype(np.int64), device=device),
            "enemy_len": torch.as_tensor(day["enemy_len"][ex].astype(np.int64), device=device),
            "ally_num": torch.as_tensor(day["ally_num"][ex], device=device),
            "enemy_num": torch.as_tensor(day["enemy_num"][ex], device=device),
        }


def prefetch_days(files, max_rows=None, seed=0):
    """Load day files in a background thread, one ahead of the consumer."""
    q = queue.Queue(maxsize=1)

    def work():
        for i, f in enumerate(files):
            q.put(load_day(f, max_rows=max_rows, seed=seed + i))
        q.put(None)

    threading.Thread(target=work, daemon=True).start()
    while True:
        d = q.get()
        if d is None:
            return
        yield d
