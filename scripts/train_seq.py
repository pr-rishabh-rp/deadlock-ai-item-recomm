"""
Phase 4c: neural sequence models (PyTorch).

    python scripts/train_seq.py --model gru        # replication of Dallmann et al. (2021)
    python scripts/train_seq.py --model gru_ctx    # the same GRU + game context (our extension)
    python scripts/train_seq.py --model transformer          # team-aware Transformer
    python scripts/train_seq.py --model transformer_noenemy  # same, without the enemy players (ablation)
    python scripts/train_seq.py --model transformer_blind    # no enemy players AND no damage-type split
    python scripts/train_seq.py --model transformer_threat          # + souls/level/kills per player
    python scripts/train_seq.py --model transformer_threat_noenemy  # same, all enemy info removed

  gru       reads only the items the player has bought so far, in order, and predicts the next
            one -- the GRU of "Sequential Item Recommendation in the MOBA Game Dota 2"
            (Dallmann, Kohlmann, Zoller, Hotho; IEEE ICDM 2021), which used no other input.
  gru_ctx   the same GRU, plus what that paper listed as future work: the buyer's hero, the items
            they own now, allies' and enemies' heroes and items, and the game state (time,
            souls, level, kills, damage taken by type, team gaps, objectives).
  transformer          team-aware Transformer in the spirit of TTIR (Villa et al. 2020) and HT4Rec
            (Araujo et al. 2022): a causal Transformer over the purchase sequence, then attention
            between the buyer, 5 allies, 6 enemies (hero + current items each) and the game state.
  transformer_noenemy  the same without the 6 enemy tokens, to measure what enemy information adds.
  transformer_blind    also without the bullet / ability split of the buyer's damage taken (which
            reveals how the enemies are built): no information about enemy builds at all.
  transformer_threat   transformer + each player's souls, level, kills and deaths at that moment,
            and how many times each enemy has killed the buyer (needs examples rebuilt with
            build_examples.py --force).
  transformer_threat_noenemy  the threat model with NO enemy information at all: no enemy players,
            no damage-type split, no enemy team souls / level / kills or gaps to them.

Training: each player's purchases in a match are one sequence; every purchase decision in it is
a prediction target (cross-entropy over all items). Early stopping on the validation days.
Saves models/<model>.pt and results/<model>_<split>.json (+ a line in results/summary.csv).

Useful options: --epochs 4  --batch 512 (sequences per batch; lower it if the GPU runs out of
memory)  --rows-per-day N (train on a sample of each day, for quick runs)  --device cpu
"""

import argparse
import math
import os
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

import common as C
import seq_data as D


# ------------------------------------------------------------------ models
class GRURec(nn.Module):
    """Item sequence -> GRU -> score for every item (Dallmann et al. style)."""

    def __init__(self, V, emb=128, hidden=256, dropout=0.2):
        super().__init__()
        self.V = V
        self.emb = nn.Embedding(V + 1, emb, padding_idx=0)   # index V = start-of-match token
        self.gru = nn.GRU(emb, hidden, batch_first=True)
        self.drop = nn.Dropout(dropout)
        self.out = nn.Linear(hidden, V)

    def state(self, b):
        start = torch.full((b["items"].shape[0], 1), self.V, device=b["items"].device, dtype=torch.long)
        h, _ = self.gru(self.emb(torch.cat([start, b["items"]], dim=1)))
        # state after reading the first `pos` items = output at index pos (index 0 = start token)
        return h[b["row"], b["pos"]]

    def forward(self, b):
        return self.out(self.drop(self.state(b)))


class GRUCtx(GRURec):
    """GRURec + game context at each decision point."""

    def __init__(self, V, n_scal, emb=128, hidden=256, ctx=64, dropout=0.2):
        super().__init__(V, emb, hidden, dropout)
        H = C.N_HEROES
        self.hero = nn.Embedding(H, 32)
        self.ally_h = nn.EmbeddingBag(H, 32, mode="sum")
        self.enemy_h = nn.EmbeddingBag(H, 32, mode="sum")
        self.own = nn.EmbeddingBag(V, ctx, mode="sum", padding_idx=0)
        self.ally = nn.EmbeddingBag(V, ctx, mode="sum", padding_idx=0)
        self.enemy = nn.EmbeddingBag(V, ctx, mode="sum", padding_idx=0)
        self.scal = nn.Sequential(nn.Linear(n_scal, ctx), nn.ReLU())
        self.register_buffer("mu", torch.zeros(n_scal))
        self.register_buffer("sd", torch.ones(n_scal))
        d = hidden + 32 * 3 + ctx * 4
        self.head = nn.Sequential(nn.Linear(d, 512), nn.ReLU(), nn.Dropout(dropout), nn.Linear(512, V))

    def forward(self, b):
        ctx = [
            self.state(b),
            self.hero(b["hero"]),
            self.ally_h(b["ally_h"]), self.enemy_h(b["enemy_h"]),
            self.own(*b["own"]), self.ally(*b["ally"]), self.enemy(*b["enemy"]),
            self.scal((b["scal"] - self.mu) / self.sd),
        ]
        return self.head(self.drop(torch.cat(ctx, dim=1)))


class TeamTransformer(nn.Module):
    """Team-aware Transformer (in the spirit of TTIR / HT4Rec).

    1. A causal Transformer reads the buyer's purchases in order (like SASRec): the state after
       the first `pos` items summarises their build so far.
    2. A second Transformer lets 13 tokens attend to each other: the buyer, 5 allies and 6 enemies
       (each = hero + the items they own right now) and one game-state token (time, souls, gaps,
       objectives...). The buyer's token also carries the sequence summary from step 1.
    3. The buyer's output token scores every item.
    With use_enemies=False the 6 enemy tokens are left out (ablation: how much do enemies matter?).
    """

    def __init__(self, V, n_scal, d=128, heads=4, seq_layers=2, team_layers=2, dropout=0.1,
                 max_len=64, use_enemies=True, blind=False, threat=False, hide_enemy_totals=False):
        super().__init__()
        self.V, self.use_enemies, self.threat = V, use_enemies, threat
        # blind: also hide the bullet / ability split of damage taken, which reveals enemy builds
        hide = [D.SCALARS.index(c) for c in ("bullet_damage_taken", "ability_damage_taken")] if blind else []
        # hide_enemy_totals: also hide enemy team souls / level / kills and the gaps to them
        if hide_enemy_totals:
            hide += [D.SCALARS.index(c) for c in ("enemy_souls", "enemy_level", "enemy_kills",
                                                  "souls_diff", "level_diff")]
        if threat:  # each player's souls, level, kills, deaths (+ kills on the buyer, enemies)
            self.ally_num = nn.Linear(len(D.THREAT_ALLY), d)
            self.enemy_num = nn.Linear(len(D.THREAT_ENEMY), d)
            self.register_buffer("a_mu", torch.zeros(len(D.THREAT_ALLY)))
            self.register_buffer("a_sd", torch.ones(len(D.THREAT_ALLY)))
            self.register_buffer("e_mu", torch.zeros(len(D.THREAT_ENEMY)))
            self.register_buffer("e_sd", torch.ones(len(D.THREAT_ENEMY)))
        self.register_buffer("keep", torch.tensor([0.0 if j in hide else 1.0 for j in range(n_scal)]))
        H = C.N_HEROES
        self.item = nn.Embedding(V + 1, d, padding_idx=0)       # index V = start-of-match token
        self.pos = nn.Embedding(max_len + 1, d)
        layer = lambda: nn.TransformerEncoderLayer(d, heads, 4 * d, dropout, batch_first=True, norm_first=True)
        self.seq = nn.TransformerEncoder(layer(), seq_layers, enable_nested_tensor=False)
        self.hero = nn.Embedding(H, d)
        self.items_bag = nn.EmbeddingBag(V, d, mode="sum", padding_idx=0)
        self.role = nn.Embedding(4, d)                            # 0 buyer, 1 ally, 2 enemy, 3 game state
        self.state = nn.Sequential(nn.Linear(n_scal, d), nn.ReLU(), nn.Linear(d, d))
        self.team = nn.TransformerEncoder(layer(), team_layers, enable_nested_tensor=False)
        self.norm = nn.LayerNorm(d)
        self.head = nn.Sequential(nn.Linear(2 * d, 4 * d), nn.ReLU(), nn.Dropout(dropout), nn.Linear(4 * d, V))
        self.register_buffer("mu", torch.zeros(n_scal))
        self.register_buffer("sd", torch.ones(n_scal))

    def sequence_state(self, b):
        items = b["items"]
        B, L = items.shape
        x = torch.cat([torch.full((B, 1), self.V, device=items.device, dtype=torch.long), items], 1)
        L = min(L + 1, self.pos.num_embeddings)
        x = x[:, :L]
        h = self.item(x) + self.pos(torch.arange(L, device=x.device))[None]
        mask = torch.triu(torch.ones(L, L, device=x.device, dtype=torch.bool), 1)  # no peeking ahead
        h = self.seq(h, mask=mask)
        return h[b["row"], b["pos"].clamp(max=L - 1)]

    def player_bags(self, flat, lens):
        """Sum of item embeddings per (decision, player)."""
        n, P = lens.shape
        per = lens.reshape(-1)
        off = torch.cat([per.new_zeros(1), per.cumsum(0)[:-1]])
        return self.items_bag(flat, off).view(n, P, -1)

    def forward(self, b):
        n = b["hero"].shape[0]
        own_flat, own_off = b["own"]
        me = (self.hero(b["hero"]) + self.items_bag(own_flat, own_off) + self.sequence_state(b)
              + self.role.weight[0])
        allies = self.hero(b["ally_h"]) + self.player_bags(b["ally"][0], b["ally_len"]) + self.role.weight[1]
        if self.threat:
            allies = allies + self.ally_num((b["ally_num"] - self.a_mu) / self.a_sd)
            # the buyer's own souls / level / kills / deaths, scaled like the allies'
            sc = b["scal"]
            own = torch.stack([sc[:, D.SCALARS.index(c)] for c in ("souls", "level", "kills", "deaths")], 1)
            me = me + self.ally_num((own - self.a_mu) / self.a_sd)
        state = self.state((b["scal"] - self.mu) / self.sd * self.keep) + self.role.weight[3]
        tokens = [me[:, None], allies, state[:, None]]
        if self.use_enemies:
            enemies = (self.hero(b["enemy_h"]) + self.player_bags(b["enemy"][0], b["enemy_len"])
                       + self.role.weight[2])
            if self.threat:
                enemies = enemies + self.enemy_num((b["enemy_num"] - self.e_mu) / self.e_sd)
            tokens.insert(2, enemies)
        out = self.norm(self.team(torch.cat(tokens, dim=1)))
        return self.head(torch.cat([out[:, 0], out[:, -1]], dim=1))


def build(name, V, n_scal):
    if name == "transformer":
        return TeamTransformer(V, n_scal)
    if name == "transformer_noenemy":
        return TeamTransformer(V, n_scal, use_enemies=False)
    if name == "transformer_blind":
        return TeamTransformer(V, n_scal, use_enemies=False, blind=True)
    if name == "transformer_threat":
        return TeamTransformer(V, n_scal, threat=True)
    if name == "transformer_threat_noenemy":   # knows NOTHING about the enemy team
        return TeamTransformer(V, n_scal, threat=True, use_enemies=False, blind=True, hide_enemy_totals=True)
    if name == "gru":
        return GRURec(V)
    if name == "gru_ctx":
        return GRUCtx(V, n_scal)
    raise SystemExit(f"unknown model {name}")


# ------------------------------------------------------------------ evaluation
@torch.no_grad()
def ranks_for(model, b):
    logits = model(b).float()
    logits[:, 0] = -math.inf
    flat, off = b["own"]                                    # never recommend owned items
    counts = torch.diff(torch.cat([off, torch.tensor([len(flat)], device=off.device)]))
    rows = torch.repeat_interleave(torch.arange(len(off), device=off.device), counts)
    logits[rows, flat] = -math.inf
    true = logits.gather(1, b["label"][:, None])
    return ((logits > true).sum(1) + 1).cpu().numpy()


def evaluate(model, files, device, batch, rows_per_day=None, autocast=None):
    model.eval()
    ranks, times = [], []
    rng = np.random.default_rng(0)
    for day in D.prefetch_days(files, max_rows=rows_per_day, seed=123):
        for b in D.batches(day, batch, False, rng, device):
            with autocast():
                ranks.append(ranks_for(model, b))
            times.append(b["time_s"])
    return C.summarize(np.concatenate(ranks), np.concatenate(times))


# ------------------------------------------------------------------ main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True,
                    choices=["gru", "gru_ctx", "transformer", "transformer_noenemy", "transformer_blind",
                             "transformer_threat", "transformer_threat_noenemy"])
    ap.add_argument("--epochs", type=int, default=4)
    ap.add_argument("--batch", type=int, default=512, help="sequences per batch")
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--rows-per-day", type=int, default=None, help="train on a sample of each day")
    ap.add_argument("--val-rows-per-day", type=int, default=100_000, help="early-stopping check size")
    ap.add_argument("--eval-rows-per-day", type=int, default=None, help="final report sample (default: all)")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--eval", nargs="*", default=["val", "test"])
    ap.add_argument("--max-train-days", type=int, default=None, help="for quick tests")
    args = ap.parse_args()

    torch.manual_seed(0)
    vocab, V = C.load_vocab()
    dev = torch.device(args.device)
    use_bf16 = dev.type == "cuda" and torch.cuda.is_bf16_supported()
    autocast = (lambda: torch.autocast("cuda", dtype=torch.bfloat16)) if use_bf16 else \
               (lambda: torch.autocast("cpu", enabled=False))
    print(f"device: {dev}{' (bf16)' if use_bf16 else ''}", flush=True)

    train_files = C.split_files("train")[:args.max_train_days]
    val_files = C.split_files("val")
    model = build(args.model, V, len(D.SCALARS)).to(dev)
    if hasattr(model, "mu"):  # scale the game-state numbers using the first training day
        first = D.load_day(train_files[0], max_rows=200_000)
        model.mu.copy_(torch.as_tensor(first["scal"].mean(0)))
        model.sd.copy_(torch.as_tensor(first["scal"].std(0) + 1e-6))
        if getattr(model, "threat", False):
            if not first["has_threat"]:
                raise SystemExit("These example files have no threat columns: run "
                                 "'python scripts/build_examples.py --force' first.")
            a = first["ally_num"].reshape(-1, first["ally_num"].shape[2])
            e = first["enemy_num"].reshape(-1, first["enemy_num"].shape[2])
            model.a_mu.copy_(torch.as_tensor(a.mean(0))); model.a_sd.copy_(torch.as_tensor(a.std(0) + 1e-6))
            model.e_mu.copy_(torch.as_tensor(e.mean(0))); model.e_sd.copy_(torch.as_tensor(e.std(0) + 1e-6))
    n_params = sum(p.numel() for p in model.parameters())
    print(f"model {args.model}: {n_params / 1e6:.1f}M parameters; {len(train_files)} training days", flush=True)

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    os.makedirs(C.MODELS, exist_ok=True)
    ckpt = os.path.join(C.MODELS, f"{args.model}.pt")
    best, bad = -1.0, 0
    rng = np.random.default_rng(0)
    for epoch in range(1, args.epochs + 1):
        model.train()
        t0, seen, loss_sum, steps = time.time(), 0, 0.0, 0
        for g in opt.param_groups:
            g["lr"] = args.lr * (0.5 ** (epoch - 1))
        files = [train_files[i] for i in rng.permutation(len(train_files))]
        for di, day in enumerate(D.prefetch_days(files, max_rows=args.rows_per_day, seed=epoch * 1000)):
            for b in D.batches(day, args.batch, True, rng, dev):
                with autocast():
                    loss = F.cross_entropy(model(b).float(), b["label"])
                opt.zero_grad(set_to_none=True)
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
                loss_sum += loss.item()
                steps += 1
                seen += len(b["label"])
            print(f"  epoch {epoch} day {di + 1}/{len(files)}: loss {loss_sum / max(steps, 1):.3f}, "
                  f"{seen:,} decisions, {(time.time() - t0) / 60:.1f} min", flush=True)
        m = evaluate(model, val_files, dev, args.batch, args.val_rows_per_day, autocast)
        r3 = m["overall"]["Recall@3"]
        print(f"epoch {epoch}: train loss {loss_sum / max(steps, 1):.3f} | val Recall@3 {r3:.4f} "
              f"(sample of {m['overall']['n']:,})", flush=True)
        if r3 > best:
            best, bad = r3, 0
            torch.save({"model": args.model, "state": model.state_dict(), "V": V,
                        "n_scal": len(D.SCALARS), "epoch": epoch}, ckpt)
        else:
            bad += 1
            if bad >= 1:
                print("validation stopped improving; stopping early", flush=True)
                break

    model.load_state_dict(torch.load(ckpt, map_location=dev)["state"])
    info = {"epochs_trained": epoch, "best_val_recall3_sample": best, "params_m": round(n_params / 1e6, 2)}
    for split in args.eval:
        m = evaluate(model, C.split_files(split), dev, args.batch, args.eval_rows_per_day, autocast)
        C.print_results(args.model, split, m)
        C.save_results(args.model, split, m, info)


if __name__ == "__main__":
    main()
