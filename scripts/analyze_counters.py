"""
Counter-buying analysis (no models): do players buy items in response to the enemy team?

    python scripts/analyze_counters.py            # all days (train, val and test)
    python scripts/analyze_counters.py --days 10  # quick look at the first 10 days

One row per player per match. For every item it measures:
  - how often the item is bought at all, and how much of that comes from "staple" heroes
    (heroes who buy it in at least half their games: the item is part of their build)
  - for every enemy hero: how much more often the item is bought when that hero is on the enemy
    team, compared within the same buyer hero, game length and patch (Mantel-Haenszel rate ratio), and how
    many extra purchases that explains
  - threat: for key counter pairs (Metal Skin vs Haze, ...), purchase rate by how far that enemy's
    souls are above or below the lobby average at 20 minutes
  - response to the enemy team's BUILD: purchase rate by how much of the enemy team's item souls
    are in spirit items at the 20-minute mark (fifths, from most gun-heavy to most spirit-heavy),
    again compared within the same buyer hero, game length and patch

Writes to results/counters/:
  item_profile.csv      one line per item: rate, staple share, strongest enemy-hero lift, build response
  enemy_hero_lifts.csv  every (item, enemy hero) pair with enough games
  build_response.csv    purchase rate of item groups by enemy spirit build
  threat_response.csv   counter purchase rate by how fed that enemy hero is (needs rebuilt examples)
  summary.txt           the headline numbers
"""

import argparse
import glob
import json
import os

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import scipy.sparse as sp

import common as C

OUT = os.path.join(C.RESULTS, "counters")
SNAPSHOT_S = 1200            # judge enemy builds at the 20-minute mark
MIN_EXPOSED = 500            # player-games needed to report an (item, enemy hero) pair
GROUPS = {
    "spirit defence": ["Spellbreaker", "Spirit Resilience", "Spirit Armor", "Spirit Shielding", "Counterspell"],
    "bullet defence": ["Bullet Resilience", "Bullet Armor", "Return Fire", "Metal Skin", "Bullet Shielding"],
    "debuff removal": ["Dispel Magic", "Debuff Reducer", "Unstoppable"],
}


# counter pairs whose purchase rate we follow against how fed that enemy is
THREAT_PAIRS = [("Metal Skin", "Haze"), ("Phantom Strike", "Vindicta"), ("Knockdown", "Vindicta"),
                ("Dispel Magic", "Shiv"), ("Counterspell", "Lash"), ("Spellbreaker", "Paradox")]
THREAT_EDGES = [-1e9, -3000, -1000, 1000, 3000, 1e9]
THREAT_LABELS = [">3k below lobby avg", "1-3k below", "about avg (±1k)", "1-3k above", ">3k above lobby avg"]


def length_bucket(seconds):
    return np.digitize(seconds, [25 * 60, 35 * 60])  # <25, 25-35, 35+ minutes


def player_games(path, V, cost, is_spirit):
    """One row per (match, player): hero, enemy heroes, items bought, enemy spirit share at 20 min."""
    names = set(pq.ParquetFile(path).schema_arrow.names)
    has_souls = "enemy_souls_each" in names
    t = pq.read_table(path, columns=["match_id", "player_slot", "hero_id", "label_idx", "time_s",
                                     "enemy_heroes", "enemy_items", "patch_date"]
                      + (["souls", "ally_souls_each", "enemy_souls_each"] if has_souls else []))
    df = pd.DataFrame({"m": t.column("match_id").to_numpy(), "s": t.column("player_slot").to_numpy(),
                       "h": t.column("hero_id").to_numpy(), "y": t.column("label_idx").to_numpy(),
                       "t": t.column("time_s").to_numpy()})
    df["key"] = df.m * 16 + df.s
    df["row"] = np.arange(len(df))
    keys, inv = np.unique(df.key.to_numpy(), return_inverse=True)
    n = len(keys)
    bought = sp.csr_matrix((np.ones(len(df), np.float32), (inv, df.y.to_numpy())), shape=(n, V))
    bought.data[:] = 1.0
    bought.sum_duplicates()
    bought.data = np.minimum(bought.data, 1.0)
    first = df.groupby(inv).row.first().to_numpy()
    hero = df.h.to_numpy()[first]
    match_len = df.groupby("m").t.transform("max").to_numpy()[first]
    eh = np.stack(t.column("enemy_heroes").to_numpy(zero_copy_only=False)[first]).astype(int)
    # enemy build at the buyer's last decision before 20 minutes (or their first decision)
    early = df[df.t <= SNAPSHOT_S]
    pick = early.groupby(inv[early.row.to_numpy()]).row.last()
    snap = first.copy()
    snap[pick.index.to_numpy()] = pick.to_numpy()
    col = t.column("enemy_items").take(snap).combine_chunks()
    inner = col.flatten()
    vals = inner.flatten().to_numpy(zero_copy_only=False).astype(int)
    off = np.asarray(inner.offsets)
    c = cost[vals]
    tot = np.add.reduceat(np.r_[c, 0], off[:-1]) * (np.diff(off) > 0)
    spi = np.add.reduceat(np.r_[c * is_spirit[vals], 0], off[:-1]) * (np.diff(off) > 0)
    tot, spi = tot.reshape(n, 6), spi.reshape(n, 6)
    team_share = np.where(tot.sum(1) >= 6000, spi.sum(1) / np.maximum(tot.sum(1), 1), np.nan)
    patch = t.column("patch_date").to_numpy(zero_copy_only=False)[first]
    # each enemy's souls vs the lobby average, at the same 20-minute moment
    if has_souls:
        es = np.asarray(t.column("enemy_souls_each").take(snap).combine_chunks().flatten()
                        .to_numpy(zero_copy_only=False), dtype=float).reshape(n, 6)
        al = np.asarray(t.column("ally_souls_each").take(snap).combine_chunks().flatten()
                        .to_numpy(zero_copy_only=False), dtype=float).reshape(n, 5)
        me = t.column("souls").to_numpy()[snap]
        lobby = (es.sum(1) + al.sum(1) + me) / 12
        enemy_lead = es - lobby[:, None]
    else:
        enemy_lead = np.full((n, 6), np.nan)
    return dict(hero=hero, enemies=eh, bought=bought, length=length_bucket(match_len),
                team_spirit=team_share, patch=patch, enemy_lead=enemy_lead)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--days", type=int, default=None, help="only the first N days (quick look)")
    args = ap.parse_args()
    vocab, V = C.load_vocab()
    name = {v["idx"]: (v["name"] or str(v["id"])) for v in vocab}
    idx = {v["name"]: v["idx"] for v in vocab if v["name"]}
    cost = np.zeros(V); is_spirit = np.zeros(V)
    for v in vocab:
        cost[v["idx"]] = v["cost"] or 0
        is_spirit[v["idx"]] = v["slot"] == "spirit"
    with open(os.path.join(C.ROOT, "data", "assets", "heroes.json"), encoding="utf-8") as f:
        hname = {h["id"]: h["name"] for h in json.load(f)}

    files = sorted(glob.glob(os.path.join(C.EXAMPLES, "*.parquet")))[:args.days]
    parts = []
    for i, f in enumerate(files):
        parts.append(player_games(f, V, cost, is_spirit))
        print(f"  {os.path.basename(f)}: {parts[-1]['hero'].shape[0]:,} player-games", flush=True)
    hero = np.concatenate([p["hero"] for p in parts])
    enemies = np.concatenate([p["enemies"] for p in parts])
    length = np.concatenate([p["length"] for p in parts])
    team_spirit = np.concatenate([p["team_spirit"] for p in parts])
    B = sp.vstack([p["bought"] for p in parts]).tocsr()
    n = len(hero)
    H = C.N_HEROES
    E = sp.csr_matrix((np.ones(enemies.size, np.float32), (np.repeat(np.arange(n), 6), enemies.ravel())),
                      shape=(n, H))
    patch = np.concatenate([p["patch"] for p in parts])
    patch_id = pd.factorize(patch)[0]
    # compare like with like: same buyer hero, same game length, same patch
    stratum = (patch_id * C.N_HEROES + hero) * 3 + length

    # ---------------- enemy hero lifts (Mantel-Haenszel rate ratio over buyer hero x game length)
    num = np.zeros((H, V)); den = np.zeros((H, V)); a_tot = np.zeros((H, V)); expected = np.zeros((H, V))
    n1_tot = np.zeros(H)
    for s in np.unique(stratum):
        r = np.flatnonzero(stratum == s)
        if len(r) < 20:
            continue
        Bs, Es = B[r], E[r]
        N = len(r)
        n1 = np.asarray(Es.sum(0)).ravel()                       # players facing each enemy hero
        n0 = N - n1
        a = (Es.T @ Bs).toarray()                                 # facing hero h AND bought item i
        tot = np.asarray(Bs.sum(0)).ravel()
        c = tot[None, :] - a                                      # not facing h, bought i
        num += a * n0[:, None] / N
        den += c * n1[:, None] / N
        a_tot += a; n1_tot += n1
        with np.errstate(divide="ignore", invalid="ignore"):
            expected += np.where(n0[:, None] > 0, n1[:, None] * c / np.maximum(n0[:, None], 1), 0)
    with np.errstate(divide="ignore", invalid="ignore"):
        rr = num / den
    rows = []
    for h in range(H):
        if n1_tot[h] < MIN_EXPOSED or h not in hname:
            continue
        for i in range(1, V):
            if a_tot[h, i] < 30 or not np.isfinite(rr[h, i]):
                continue
            rows.append({"item": name[i], "enemy_hero": hname[h], "games_vs_hero": int(n1_tot[h]),
                         "rate_vs_hero": a_tot[h, i] / n1_tot[h], "rate_ratio_same_hero_length_patch": rr[h, i],
                         "extra_purchases": a_tot[h, i] - expected[h, i]})
    lifts = pd.DataFrame(rows).sort_values("rate_ratio_same_hero_length_patch", ascending=False)

    # ---------------- staple share: purchases by heroes who buy the item in >= 50% of games
    hero_games = np.bincount(hero, minlength=H).astype(float)
    Hm = sp.csr_matrix((np.ones(n, np.float32), (hero, np.arange(n))), shape=(H, n))
    by_hero = (Hm @ B).toarray()                                  # purchases per (buyer hero, item)
    rate_hero = by_hero / np.maximum(hero_games[:, None], 1)
    staple = (rate_hero >= 0.5) & (hero_games[:, None] >= 200)
    total_buys = by_hero.sum(0)

    # ---------------- response to enemy spirit build (fifths), standardised to the overall hero x length mix
    ok = np.isfinite(team_spirit)
    q = np.full(n, -1)
    q[ok] = pd.qcut(team_spirit[ok], 5, labels=False)
    weights = pd.Series(stratum[ok]).value_counts(normalize=True)

    def standardized_rate(cols, quint):
        y = np.asarray(B[:, cols].sum(1)).ravel() > 0
        d = pd.DataFrame({"s": stratum, "q": q, "y": y})[ok]
        g = d[d.q == quint].groupby("s").y.mean()
        w = weights.reindex(g.index).fillna(0)
        return float((g * w).sum() / w.sum()) if w.sum() else np.nan

    group_rows = []
    for gname, items in GROUPS.items():
        cols = [idx[x] for x in items if x in idx]
        for k, label in enumerate(["most gun-heavy", "gun", "mixed", "spirit", "most spirit-heavy"]):
            group_rows.append({"group": gname, "enemy_build": label,
                               "enemy_spirit_share": float(np.nanmean(team_spirit[q == k])),
                               "bought_rate_standardized": standardized_rate(cols, k)})
    build = pd.DataFrame(group_rows)

    # ---------------- threat: counter purchases by how fed that enemy is (souls vs lobby average)
    enemy_lead = np.concatenate([p["enemy_lead"] for p in parts])
    hid = {v: k for k, v in hname.items()}
    threat_rows = []
    if np.isfinite(enemy_lead).any():
        for item, foe in THREAT_PAIRS:
            if item not in idx or foe not in hid:
                continue
            i, h = idx[item], hid[foe]
            y = np.asarray(B[:, i].todense()).ravel() > 0
            at = enemies == h
            lead = np.where(at.any(1), (enemy_lead * at).sum(1), np.nan)
            absent = ~at.any(1)
            d = pd.DataFrame({"s": stratum, "y": y})
            w = d.s.value_counts(normalize=True)

            def std(mask):
                g = d[mask].groupby("s").y.mean()
                ww = w.reindex(g.index).fillna(0)
                return float((g * ww).sum() / ww.sum()) if ww.sum() else np.nan
            base = std(absent)
            b = np.digitize(lead, THREAT_EDGES[1:-1])
            for k, lab in enumerate(THREAT_LABELS):
                m = np.isfinite(lead) & (b == k)
                if m.sum() < 100:
                    continue
                r_ = std(m)
                threat_rows.append({"item": item, "enemy_hero": foe, f"{foe}_souls_at_20min": lab,
                                    "games": int(m.sum()), "bought_rate": r_, "rate_without_hero": base,
                                    "ratio": r_ / base if base else np.nan})
    threat = pd.DataFrame(threat_rows)

    profile = []
    for i in range(1, V):
        if total_buys[i] < 200:
            continue
        li = lifts[lifts.item == name[i]]
        top = li.iloc[0] if len(li) else None
        lo, hi = standardized_rate([i], 0), standardized_rate([i], 4)
        profile.append({
            "item": name[i], "games_bought_rate": total_buys[i] / n,
            "staple_share": by_hero[staple[:, i], i].sum() / total_buys[i],
            "staple_heroes": ", ".join(hname.get(h, str(h)) for h in np.flatnonzero(staple[:, i])),
            "strongest_enemy_hero": None if top is None else top.enemy_hero,
            "strongest_rate_ratio": None if top is None else top.rate_ratio_same_hero_length_patch,
            "spirit_build_ratio": hi / lo if lo else np.nan,
        })
    profile = pd.DataFrame(profile).sort_values("games_bought_rate", ascending=False)

    os.makedirs(OUT, exist_ok=True)
    lifts.to_csv(os.path.join(OUT, "enemy_hero_lifts.csv"), index=False)
    build.to_csv(os.path.join(OUT, "build_response.csv"), index=False)
    profile.to_csv(os.path.join(OUT, "item_profile.csv"), index=False)
    if len(threat):
        threat.to_csv(os.path.join(OUT, "threat_response.csv"), index=False)

    reactive = profile[(profile.strongest_rate_ratio >= 1.25) |
                       (profile.spirit_build_ratio >= 1.25) | (profile.spirit_build_ratio <= 0.8)]
    react_share = total_buys[[idx[x] for x in reactive.item if x in idx]].sum() / total_buys.sum()
    top_extra = lifts[lifts.rate_ratio_same_hero_length_patch > 1].sort_values("extra_purchases", ascending=False)
    lines = [
        f"player-games analysed: {n:,} ({len(files)} days)",
        f"items bought in at least 200 games: {len(profile)}",
        f"items whose purchase rate moves >=25% with the enemy team (hero or build): {len(reactive)}",
        f"share of all item purchases that are those items: {react_share:.1%}",
        f"share of purchases of all items made by 'staple' heroes (item is in their usual build): "
        f"{(by_hero * staple).sum() / total_buys.sum():.1%}",
        "",
        "strongest enemy-hero lifts (same buyer hero, game length and patch), at least 500 games:",
        lifts.head(15).to_string(index=False, float_format=lambda x: f"{x:.3f}"),
        "",
        "most extra purchases explained by an enemy hero:",
        top_extra.head(10).to_string(index=False, float_format=lambda x: f"{x:.3f}"),
        f"  sum of extra purchases over all pairs with ratio > 1: "
        f"{top_extra.extra_purchases.clip(lower=0).sum() / total_buys.sum():.2%} of all purchases "
        f"(upper bound: pairs overlap)",
        "",
        "item groups by enemy team build at 20 min (standardized to the same buyer heroes, game lengths and patches):",
        build.to_string(index=False, float_format=lambda x: f"{x:.3f}"),
    ]
    if len(threat):
        lines += ["", "counter purchases by how fed that enemy is at 20 min (souls vs lobby average; same "
                  "buyer heroes, game lengths and patches):"]
        for (item, foe), g in threat.groupby(["item", "enemy_hero"], sort=False):
            lines.append(f"  {item} vs {foe} (no {foe}: {g.rate_without_hero.iat[0]:.1%}): " + " | ".join(
                f"{r[f'{foe}_souls_at_20min']}: {r.bought_rate:.1%} (x{r.ratio:.2f})" for _, r in g.iterrows()))
    with open(os.path.join(OUT, "summary.txt"), "w", encoding="utf-8") as f:
        f.write("\n".join(lines))
    print("\n".join(lines))


if __name__ == "__main__":
    main()
