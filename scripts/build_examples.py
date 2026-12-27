"""
Phase 3: build training examples -- one per item-buying decision, with the game state at that second.

    python scripts/build_examples.py            # every cleaned day
    python scripts/build_examples.py --force    # rebuild days already built

Reads data/clean/* and writes:

    data/examples/<day>.parquet   one row per purchase decision (the label is the item bought)
    data/vocab/items.json         item id <-> model index (0 = padding)

What one example holds (the state just BEFORE the purchase):
  ids / label   match_id, player_slot, time_s, buy_order, label_idx, label_item_id, label_cost, ...
  buyer         hero_id, team, souls (estimated), unspent souls (estimated), level, kills/deaths
                (exact, from the deaths table), assists, damage dealt / taken, bullet vs ability
                damage taken, owned items, every earlier purchase in order
  allies        5 hero ids + each ally's owned items (slot order)
  enemies       6 hero ids + each enemy's owned items (slot order)
  threat        for every ally and enemy: souls, level, kills, deaths at that moment
                (ally_souls_each, enemy_souls_each, ...), and how many times each enemy has
                killed the buyer so far (enemy_kills_on_me)
  team state    souls / level / kills for both teams and their differences, buildings and
                mid-bosses taken by each side
  match         average rank, patch, date, split (train / val / test, by date)

Purchases that are not real decisions are kept as state but not used as labels:
  - a component bought and built into a bigger item within 5 s (the bigger item is the decision)
  - an item sold back within 10 s (a misclick)

Souls and level are only recorded every 3 minutes; values in between are linear estimates.
"""

import argparse
import glob
import json
import os

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CLEAN = os.path.join(ROOT, "data", "clean")
OUT = os.path.join(ROOT, "data", "examples")
VOCAB_DIR = os.path.join(ROOT, "data", "vocab")

QUICK_COMPONENT_S = 5     # component upgraded within this many seconds -> not a label
MISCLICK_S = 10           # item sold within this many seconds -> not a label
SPLITS = [("train", "2026-11-26"), ("val", "2026-12-03"), ("test", "9999-12-31")]  # [name, day before which]


# ------------------------------------------------------------------ vocabulary
def load_vocab():
    os.makedirs(VOCAB_DIR, exist_ok=True)
    path = os.path.join(VOCAB_DIR, "items.json")
    if os.path.exists(path):
        with open(path, encoding="utf-8") as f:
            vocab = json.load(f)
    else:
        with open(os.path.join(ROOT, "data", "assets", "items.json"), encoding="utf-8") as f:
            ups = sorted((i for i in json.load(f) if i["type"] == "upgrade"), key=lambda i: i["id"])
        idx_of_class = {i["class_name"]: n + 1 for n, i in enumerate(ups)}
        vocab = [{"idx": n + 1, "id": i["id"], "name": i["name"], "slot": i.get("item_slot_type"),
                  "tier": i.get("item_tier"), "cost": i.get("cost"), "shopable": i.get("shopable"),
                  "components": [idx_of_class[c] for c in (i.get("component_items") or [])
                                 if c in idx_of_class]}
                 for n, i in enumerate(ups)]
        with open(path, "w", encoding="utf-8") as f:
            json.dump(vocab, f, indent=1)
    return ({v["id"]: v["idx"] for v in vocab},
            {v["idx"]: set(v.get("components") or []) for v in vocab})


def split_for(day):
    for name, before in SPLITS:
        if day < before:
            return name


# ------------------------------------------------------------------ helpers
def interp(t, times, values):
    """Linear estimate at t from 3-minute snapshots, starting from 0 at time 0."""
    return np.interp(t, np.concatenate(([0], times)), np.concatenate(([0], values)))


def step(t, times, values):
    """Last snapshot value at or before t (0 before the first snapshot)."""
    i = np.searchsorted(times, t, side="right") - 1
    return np.where(i >= 0, values[np.clip(i, 0, None)], 0)


def load_day(day):
    def rd(table, required=True):
        path = os.path.join(CLEAN, table, f"{day}.parquet")
        if not os.path.exists(path):
            if required:
                raise FileNotFoundError(path)
            return None
        return pd.read_parquet(path)
    return {t: rd(t, t not in ("deaths", "snapshot_extras"))
            for t in ["matches", "players", "purchases", "snapshots", "objectives",
                      "deaths", "snapshot_extras"]}


# ------------------------------------------------------------------ one match
def build_match(mid, minfo, players, purch, snaps, objs, deaths, extras, vocab, components):
    slots = players.player_slot.to_numpy()
    team_of = dict(zip(players.player_slot, players.team))
    hero_of = dict(zip(players.player_slot, players.hero_id))

    # purchase log of the whole match, as arrays
    purch = purch.sort_values(["bought_at_s", "player_slot", "buy_order"])
    p_slot = purch.player_slot.to_numpy()
    p_t = purch.bought_at_s.to_numpy()
    p_ord = purch.buy_order.to_numpy()
    p_idx = purch.item_id.map(vocab).fillna(0).astype(np.int16).to_numpy()
    p_cost = purch.cost.fillna(0).to_numpy()
    p_rem = purch.removed_at_s.fillna(np.inf).to_numpy()
    p_item = purch.item_id.to_numpy()
    held_for = p_rem - p_t
    is_label = ~(((purch.end_state == "upgraded").to_numpy() & (held_for <= QUICK_COMPONENT_S)) |
                 ((purch.end_state == "sold").to_numpy() & (held_for <= MISCLICK_S)))
    is_label &= p_idx > 0
    lab = np.flatnonzero(is_label)
    if len(lab) == 0:
        return []
    T = p_t[lab]                                   # decision times
    B = p_slot[lab]                                # buyers

    # owned[l, j]: purchase j is in its owner's inventory just before decision l
    bought_before = (p_t[None, :] < T[:, None]) | (
        (p_t[None, :] == T[:, None]) & (p_slot[None, :] == B[:, None]) & (p_ord[None, :] < p_ord[lab][:, None]))
    owned = bought_before & (p_rem[None, :] >= T[:, None])

    # per-player time series, evaluated at every decision time
    def by_slot(df, cols):
        if df is None or not len(df):
            return {}
        df = df.sort_values(["player_slot", "time_s"])
        sl = df.player_slot.to_numpy()
        arrs = {c: df[c].to_numpy().astype(float) for c in ["time_s"] + cols}
        cuts = np.flatnonzero(np.diff(sl)) + 1
        starts, ends = np.r_[0, cuts], np.r_[cuts, len(sl)]
        return {sl[a]: {c: v[a:e] for c, v in arrs.items()} for a, e in zip(starts, ends)}
    snap_cols = ["net_worth", "level", "assists", "player_damage", "player_damage_taken", "kills", "deaths"]
    SN = by_slot(snaps, snap_cols)
    EX = by_slot(extras, ["bullet_damage_taken", "ability_damage_taken"])
    pair_times = {}
    if deaths is not None and len(deaths):
        d_v = deaths.victim_slot.to_numpy(); d_k = deaths.killer_slot.to_numpy(); d_t = deaths.time_s.to_numpy()
        for k_, v_, t_ in zip(d_k, d_v, d_t):
            if k_ == k_:  # not NaN (a hero killed them)
                pair_times.setdefault((int(k_), int(v_)), []).append(t_)
        pair_times = {k: np.sort(v) for k, v in pair_times.items()}
    S = {}
    nan = np.full(len(T), np.nan)
    for s in slots:
        S[s] = {}
        sn = SN.get(s)
        for col, how in [("net_worth", interp), ("level", interp), ("assists", step),
                         ("player_damage", interp), ("player_damage_taken", interp)]:
            S[s][col] = how(T, sn["time_s"], sn[col]) if sn else np.zeros(len(T))
        ex = EX.get(s)
        for col in ["bullet_damage_taken", "ability_damage_taken"]:
            S[s][col] = interp(T, ex["time_s"], ex[col]) if ex else nan
        # exact deaths and kills from the deaths table (fall back to snapshots)
        if deaths is not None and len(deaths):
            S[s]["deaths"] = np.searchsorted(np.sort(d_t[d_v == s]), T, side="left").astype(float)
            S[s]["kills"] = np.searchsorted(np.sort(d_t[d_k == s]), T, side="left").astype(float)
        else:
            for col in ["kills", "deaths"]:
                S[s][col] = step(T, sn["time_s"], sn[col]) if sn else np.zeros(len(T))
        c = np.flatnonzero(p_slot == s)
        S[s]["inv_value"] = (owned[:, c] * p_cost[c][None, :]).sum(axis=1)

    # objectives taken by each side up to each decision
    # destroyed_at_s is 0 for buildings that were never destroyed (mostly the winner's): not taken
    o_t = objs.destroyed_at_s.where(objs.destroyed_at_s > 0).fillna(np.inf).to_numpy()
    o_kind = objs.kind.to_numpy()
    o_owner = objs.owner_team.to_numpy()

    def taken(kind, by_team):
        if kind == "building":   # owner_team = team that LOST the building
            sel = (o_kind == kind) & (o_owner == 1 - by_team)
        else:                    # mid boss: owner_team = team that claimed it
            sel = (o_kind == kind) & (o_owner == by_team)
        return (o_t[sel][None, :] <= T[:, None]).sum(axis=1)

    cols_of = {s: np.flatnonzero(p_slot == s) for s in slots}
    teams = {0: [s for s in slots if team_of[s] == 0], 1: [s for s in slots if team_of[s] == 1]}
    team_sum = {(tm, c): sum(S[s][c] for s in teams[tm]) for tm in (0, 1)
                for c in ["net_worth", "kills"]}
    team_lvl = {tm: sum(S[s]["level"] for s in teams[tm]) / max(len(teams[tm]), 1) for tm in (0, 1)}
    built = {(k, tm): taken(k, tm) for k in ("building", "mid_boss") for tm in (0, 1)}

    rows = []
    for li, j in enumerate(lab):
        b, t = p_slot[j], p_t[j]
        tm, en = team_of[b], 1 - team_of[b]
        allies = [s for s in teams[tm] if s != b]
        enemies = teams[en]
        own_li = owned[li]
        inv = lambda s: p_idx[cols_of[s][own_li[cols_of[s]]]].tolist()
        cb = cols_of[b]
        hist = p_idx[cb[bought_before[li, cb]]].tolist()
        own_b = cb[own_li[cb]]
        # an upgrade costs less when you already own its component
        comp = components.get(int(p_idx[j]), set())
        discount = float(sum(p_cost[k] for k in own_b if int(p_idx[k]) in comp))
        Sb = S[b]
        nw = Sb["net_worth"][li]
        row = {
            "match_id": mid, "player_slot": int(b), "time_s": int(t), "buy_order": int(p_ord[j]),
            "label_idx": int(p_idx[j]), "label_item_id": int(p_item[j]),
            "label_cost": float(p_cost[j]),
            "label_price_paid": float(max(p_cost[j] - discount, 0.0)),
            "hero_id": int(hero_of[b]), "team": int(tm), "won": bool(minfo["winning_team"] == tm),
            "souls": float(nw), "inventory_value": float(Sb["inv_value"][li]),
            "unspent_souls": float(max(nw - Sb["inv_value"][li], 0.0)),
            "level": float(Sb["level"][li]), "kills": int(Sb["kills"][li]),
            "deaths": int(Sb["deaths"][li]), "assists": int(Sb["assists"][li]),
            "damage_dealt": float(Sb["player_damage"][li]),
            "damage_taken": float(Sb["player_damage_taken"][li]),
            "bullet_damage_taken": float(Sb["bullet_damage_taken"][li]),
            "ability_damage_taken": float(Sb["ability_damage_taken"][li]),
            "own_items": p_idx[own_b].tolist(),
            "history": hist,
            "ally_heroes": [int(hero_of[s]) for s in allies],
            "ally_items": [inv(s) for s in allies],
            "enemy_heroes": [int(hero_of[s]) for s in enemies],
            "enemy_items": [inv(s) for s in enemies],
            "team_souls": float(team_sum[(tm, "net_worth")][li]),
            "enemy_souls": float(team_sum[(en, "net_worth")][li]),
            "team_level": float(team_lvl[tm][li]), "enemy_level": float(team_lvl[en][li]),
            "team_kills": int(team_sum[(tm, "kills")][li]),
            "enemy_kills": int(team_sum[(en, "kills")][li]),
            "buildings_taken": int(built[("building", tm)][li]),
            "buildings_lost": int(built[("building", en)][li]),
            "midboss_taken": int(built[("mid_boss", tm)][li]),
            "midboss_lost": int(built[("mid_boss", en)][li]),
        }
        # per-player threat state at this moment: souls, level, kills, deaths (+ kills on the buyer)
        for side, group in (("ally", allies), ("enemy", enemies)):
            row[f"{side}_souls_each"] = [float(S[s]["net_worth"][li]) for s in group]
            row[f"{side}_level_each"] = [float(S[s]["level"][li]) for s in group]
            row[f"{side}_kills_each"] = [int(S[s]["kills"][li]) for s in group]
            row[f"{side}_deaths_each"] = [int(S[s]["deaths"][li]) for s in group]
        row["enemy_kills_on_me"] = [int(np.searchsorted(pair_times.get((int(s), int(b)), np.empty(0)), t, side="left"))
                                    for s in enemies]
        row["souls_diff"] = row["team_souls"] - row["enemy_souls"]
        row["level_diff"] = row["team_level"] - row["enemy_level"]
        rows.append(row)
    return rows


# ------------------------------------------------------------------ one day
def build_day(day, vocab, components, force=False):
    out_path = os.path.join(OUT, f"{day}.parquet")
    if os.path.exists(out_path) and not force:
        return f"{day}: already built, skipping"
    d = load_day(day)
    m = d["matches"].set_index("match_id")
    groups = {k: dict(tuple(v.groupby("match_id"))) if v is not None else {}
              for k, v in d.items() if k != "matches"}
    empty = {k: (v.iloc[:0] if v is not None else None) for k, v in d.items()}
    rows = []
    for mid, minfo in m.iterrows():
        get = lambda k: groups[k].get(mid, empty[k])
        rows.extend(build_match(mid, minfo, get("players"), get("purchases"), get("snapshots"),
                                get("objectives"), get("deaths") if d["deaths"] is not None else None,
                                get("snapshot_extras") if d["snapshot_extras"] is not None else None,
                                vocab, components))
    df = pd.DataFrame(rows)
    df["average_badge"] = df.match_id.map(m["average_badge"])
    df["patch_date"] = df.match_id.map(m["patch_date"])
    df["day"] = day
    df["split"] = split_for(day)
    os.makedirs(OUT, exist_ok=True)
    df.to_parquet(out_path, index=False, compression="zstd")
    return f"{day}: {len(df):,} examples from {len(m):,} matches ({split_for(day)})"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--days", nargs="*", help="specific days, YYYY-MM-DD (default: all cleaned days)")
    args = ap.parse_args()
    vocab, components = load_vocab()
    days = args.days or sorted(os.path.basename(p)[:10] for p in glob.glob(os.path.join(CLEAN, "matches", "*.parquet")))
    for day in days:
        print(build_day(day, vocab, components, args.force), flush=True)


if __name__ == "__main__":
    main()
