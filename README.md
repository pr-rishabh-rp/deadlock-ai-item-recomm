# Deadlock AI Item Recommender

Master's project: recommend the next item a Deadlock player should buy, given the game state
(heroes, everyone's items, soul and level gaps, objectives).

## Setup (once)

```
pip install -r requirements.txt
```

(Anaconda users: run it in an Anaconda Prompt from this folder.)

## Phase 1: download data

```
python scripts/download.py
```

Defaults: ranked, normal-mode matches, both teams averaging Phantom 1 or higher (badge 91+),
from 2026-09-30 (the day after the City Never Sleeps update) to today. About 2,700 matches
per day, roughly 10 KB per match compressed, so the full range is about 2 GB.

Options: `--start 2026-11-01 --end 2026-11-07` (date range, UTC), `--min-badge 111` (Eternus only).
It is safe to stop with Ctrl+C and re-run; finished days are skipped.

Output: `data/raw/matches_YYYY-MM-DD.ndjson.gz` and reference lists in `data/assets/`.

## Phase 2: clean

```
python scripts/clean.py
```

Writes Parquet tables to `data/clean/<table>/<day>.parquet`, plus `data/clean/report_<day>.json`
(what was dropped and why).

| Table | One row per | Key columns |
|---|---|---|
| matches | match | start_time, duration_s, winning_team, average_badge, patch_date, patch_title, is_patch_day |
| players | player | hero_id, hero_name, team, won, final kills/deaths/assists, net_worth, level |
| purchases | shop item bought | item_name, slot_type, tier, cost, bought_at_s, removed_at_s, end_state (kept / sold / upgraded), upgraded_into_item_id |
| abilities | ability unlock or upgrade point | ability_name, time_s, event, ability_level |
| snapshots | player every 3 min | time_s, net_worth, level, kills, deaths, damage dealt/taken, healing, ... |
| objectives | building or mid-boss | objective, owner_team, destroyed_at_s |

Matches dropped: not 12 players, unscored, low-priority or new-player pool, shorter than 15 minutes,
any player abandoned, missing item data.

Read everything at once with pandas:

```python
import pandas as pd
purchases = pd.read_parquet("data/clean/purchases")   # reads every day's file
```

## Phase 1b + 2b: extras (damage type, deaths, kill types)

After the main download and `clean.py`:

```
python scripts/download_extras.py
python scripts/clean_extras.py
```

`download_extras.py` fetches, for the same days and filters: damage taken split into bullet and
ability damage (per 3-minute tick), every death (time, killer's slot, respawn time), and kills split
into bullet / ability / melee. Output: `data/raw_extras/extras_YYYY-MM-DD.ndjson.gz`.
It uses the same rate-limit pacing (expect roughly 4-5 hours without an API key).

`clean_extras.py` adds two tables for the matches `clean.py` kept:

| Table | One row per | Key columns |
|---|---|---|
| deaths | death | time_s, victim_slot, victim_team, killer_slot, killer_team, respawn_s |
| snapshot_extras | player every 3 min | bullet_damage_taken, ability_damage_taken, bullet_kills, ability_kills, melee_kills (running totals) |

Kills and deaths at any exact second come from `deaths` (count rows up to that time); assists only
exist at the 3-minute snapshots.

## Phase 3: training examples

```
python scripts/build_examples.py
```

Run after `clean.py` and `clean_extras.py`. About 1 minute per day (roughly 1 hour for all 72 days),
about 55 MB per day (about 4 GB in total). Safe to stop and re-run; finished days are skipped.

Output:
- `data/examples/<day>.parquet`: one row per item-buying decision (about 535,000 per day).
- `data/vocab/items.json`: item id to model index (0 = padding), with names, slot, tier, cost and components.

Each example is the game state just **before** the purchase:

| Group | Columns |
|---|---|
| Label | `label_idx` (model index), `label_item_id`, `label_cost`, `label_price_paid` (after component discount) |
| Buyer | `hero_id`, `team`, `time_s`, `souls`, `unspent_souls`, `inventory_value`, `level`, `kills`, `deaths`, `assists`, `damage_dealt`, `damage_taken`, `bullet_damage_taken`, `ability_damage_taken` |
| Buyer items | `own_items` (owned now), `history` (every earlier purchase, in order) |
| Allies / enemies | `ally_heroes` (5), `ally_items` (5 lists), `enemy_heroes` (6), `enemy_items` (6 lists) |
| Team state | `team_souls`, `enemy_souls`, `souls_diff`, `team_level`, `enemy_level`, `level_diff`, `team_kills`, `enemy_kills`, `buildings_taken`, `buildings_lost`, `midboss_taken`, `midboss_lost` |
| Match | `match_id`, `player_slot`, `average_badge`, `patch_date`, `day`, `split` |
| Outcome | `won`: whether the buyer's team won. **Never use it as a model input**; it is only for the win-probability stage. |

Splits by date: `train` before 2026-11-26, `val` 2026-11-26 to 2026-12-02, `test` 2026-12-03 onward.

Not used as labels (still counted in the game state): components built into a bigger item within
5 seconds, and items sold back within 10 seconds.

Estimates: souls, level and damage are only recorded every 3 minutes, so values in between are linear
estimates (they use the next snapshot, a mild look-ahead). Kills and deaths are exact. `unspent_souls` is
souls minus the value of owned items; the player could afford the item they bought in about 80% of
examples, and within 500 souls in about 95%. It is weakest in the first 3 minutes.

## Phase 4: baselines and gradient-boosted trees

Install the new packages once: `pip install -r requirements.txt` (adds scipy and xgboost; the Windows
xgboost package includes NVIDIA GPU support).

```
python scripts/baselines.py
python scripts/train_gbm.py
```

Every model is scored the same way (`scripts/common.py`) on the `val` and `test` days. For each
purchase decision the model ranks every item (items already owned are excluded), and we check where
the item actually bought lands:

| Metric | Meaning |
|---|---|
| Recall@k | share of decisions where the bought item is in the model's top k (k = 1, 3, 5, 10) |
| NDCG@k | like Recall@k, but rank 1 counts more than rank k |
| MRR | average of 1 / rank |

Results are also broken down by game phase (0-3, 3-10, 10-20, 20-30, 30+ minutes).

`baselines.py` (about a minute) trains four simple recommenders on the training days: most popular item
overall, most popular for the hero, most popular for the hero at this game time, and a Markov chain
(what this hero buys right after the item they just bought).

`train_gbm.py` trains XGBoost on a 2 million example sample (`--train-rows`), with early stopping on the
validation days, on the GPU (`--device cuda`, the default). Expect roughly 10-30 minutes on a GPU. If it
runs out of GPU memory, use `--train-rows 1000000`. Without a GPU: `--device cpu --train-rows 300000`.
Saves `models/gbm.ubj` and `results/gbm_feature_importance.csv`.

Every run writes `results/<model>_<split>.json` (full metrics) and adds a line to `results/summary.csv`
(one table comparing all models).

## Phase 4c: GRU sequence models (PyTorch)

Install PyTorch with GPU support once (pick the CUDA version for your driver from pytorch.org), e.g.
`pip install torch --index-url https://download.pytorch.org/whl/cu126`, then check
`python -c "import torch; print(torch.cuda.is_available())"` prints `True`.

```
python scripts/train_seq.py --model gru        # replication of Dallmann et al. (2021)
python scripts/train_seq.py --model gru_ctx    # the same GRU + game context (our extension)
```

- `gru`: reads only the items bought so far, in order, and predicts the next one. This is the best
  model of Dallmann, Kohlmann, Zoller and Hotho, "Sequential Item Recommendation in the MOBA Game
  Dota 2" (IEEE ICDM 2021, arXiv:2201.08724), which used no other input.
- `gru_ctx`: the same GRU plus the buyer's hero and owned items, allies' and enemies' heroes and items,
  and the game state (time, souls, level, kills, damage taken by type, team gaps, objectives). This is
  the context the paper lists as future work.

Each player's purchases in a match form one sequence; every purchase decision in it is a training
target. Days stream from disk one at a time. Up to 4 epochs (`--epochs`), with early stopping on the
validation days. If the GPU runs out of memory, lower `--batch` (default 512 sequences). Expect roughly
30-60 minutes per model on a GPU. Saves `models/<model>.pt`; results go to `results/` like the others.

### Team-aware Transformer

```
python scripts/train_seq.py --model transformer
python scripts/train_seq.py --model transformer_noenemy
```

- `transformer`: in the spirit of TTIR (Villa et al. 2020) and HT4Rec (Araujo et al. 2022). A causal
  Transformer reads the buyer's purchases in order; then the buyer, 5 allies, 6 enemies (each = hero +
  items owned right now) and one game-state token attend to each other, and the buyer's token scores
  every item.
- `transformer_noenemy`: the same model without the 6 enemy tokens. Comparing the two measures how much
  knowing the enemy team improves recommendations.

Slower than the GRU (attention over 13 players for every decision); expect roughly 1-2 hours per model
on a GPU. Lower `--batch` if the GPU runs out of memory.

## Why doesn't knowing the enemy team help? (counter analysis)

The Transformer scored almost the same with and without the enemy players. Three scripts test why:

```
python scripts/train_seq.py --model transformer_blind   # no enemy players AND no bullet/ability damage split
python scripts/analyze_counters.py                       # data only: how much do players react to enemies?
python scripts/compare_counters.py                       # do the models follow enemy builds?
```

(`run_counters.bat` runs all three in order.)

- `transformer_blind`: the `transformer_noenemy` ablation still knew how much bullet vs ability damage
  the buyer was taking, which reveals how the enemies are built. This version hides that too.
- `analyze_counters.py` (minutes, no GPU): one row per player per match, compared within the same buyer
  hero, game length and patch. For each item: how often it's bought, how much of that comes from heroes
  who buy it in at least half their games (part of their build), how much more often it's bought
  against each enemy hero, and how purchases follow the enemy team's spirit vs gun build.
  Writes `results/counters/` (`summary.txt`, `item_profile.csv`, `enemy_hero_lifts.csv`, `build_response.csv`).
- `compare_counters.py` (GPU, roughly 30-60 minutes): runs `transformer`, `transformer_noenemy` and
  `transformer_blind` on the test days. Reports Recall@3 on counter items vs build items, which items
  gain most from seeing the enemy, and whether each model's predicted chance of buying spirit / bullet
  defence rises with the enemy's spirit build the way real purchases do (`model_groups.txt`,
  `model_items.csv`, `model_build_curve.csv`).

### Threat-aware Transformer (souls, level, kills per player)

`build_examples.py` now also records, for every ally and enemy at the moment of each purchase, their
souls, level, kills and deaths (`ally_souls_each`, `enemy_level_each`, ...) and how many times each
enemy has killed the buyer (`enemy_kills_on_me`). Rebuild once with `python scripts/build_examples.py --force`
(the old columns are unchanged, so earlier models still work).

```
python scripts/train_seq.py --model transformer_threat           # + each player's souls/level/kills/deaths
python scripts/train_seq.py --model transformer_threat_noenemy   # same model, ALL enemy info removed
```

`transformer_threat_noenemy` knows nothing about the enemy team: no enemy players, no bullet/ability
damage split, and no enemy team souls / level / kills or the gaps to them. It still knows its own
team, its own deaths and the buildings / mid-bosses taken.

The counter scripts then also report threat curves: for Metal Skin vs Haze, Phantom Strike and Knockdown
vs Vindicta, Dispel Magic vs Shiv, Counterspell vs Lash and Spellbreaker vs Paradox, the purchase rate
by how far that enemy's souls are above or below the lobby average (`threat_response.csv`, and actual
vs predicted per model in `model_threat_curve.csv`).

`run_threat.bat` runs everything in order: rebuild examples, train `transformer_blind`,
`transformer_threat` and `transformer_threat_noenemy`, then both counter analyses.

## Counter value: which items help win against which heroes?

`analyze_counters.py` shows what players buy against each hero. This step asks whether it works:
does buying a counter raise the chance of winning?

```
python scripts/fix_buildings.py      # once: repairs a leak in the buildings columns (see Data notes)
python scripts/counter_value.py      # training days; ~1-2 h, uses the GPU for the win model
```

(`run_counter_value.bat` runs both, then retrains every model that used the buildings columns.)

- **Candidates come from Valve, not from us.** `data/assets/shop_filters_ingame.json` lists the in-game
  shop filters, read from the shop in the hideout (screenshots in `data/assets/shop_screens/`). The
  counter candidates are all Disruption items (Anti-Healing, Stun, Silence, Disarm, Curse,
  Immobilize, Slow, vulnerabilities, damage / fire-rate reductions) plus the Defense filters Anti-CC,
  Invulnerability and Debuff / Physical / Spirit / Melee / Slow Resistance: 87 items.
- **Win model.** XGBoost on the game state only (time, soul / level / kill gaps, buildings,
  mid-bosses, rank, each player's soul lead, the 12 heroes, patch). It is cross-fitted by match,
  so a match's baseline comes from a model that never saw it, and then recalibrated.
- **Counter model**, per item, on purchase decisions from 5 minutes on where the buyer doesn't own
  the item yet. It's a logistic regression with the baseline as offset. It compares "bought C now"
  with whatever else the player bought at that moment, separately for each buyer hero and game
  phase, and asks how much more that helps when hero H is on the enemy team. The answer is given at
  H's average soul lead and at 3k behind or 3k ahead of the lobby. It also asks how much less it's
  worth when an ally already owns it. Standard errors are clustered by match.
- **Per filter as well**: "buy any Anti-Healing item" among players who own none, with team
  coverage = allies owning one.
- **Placebos.** The same fit with H on the buyer's *own* team should give nothing. So should the
  same fits for the 30 most-bought items that are in none of the counter filters, and for 20
  random groups of them. The spread of the placebo z-scores is used to scale the counter z-scores
  before the false-discovery-rate correction (`z_adj`, `q`).

Writes `results/counters/value/`: `pairs.csv` (every item / filter x enemy hero with at least 150
purchases against that hero), `baseline_quality.csv` (win-model log-loss, AUC by phase, calibration),
`summary.txt`. Effects are in win-percentage points. They are state-adjusted associations, not
experiments: a counter is often bought *because* that hero is winning the game, which pulls
estimates towards zero. That's why the placebos are reported next to them.

## Sample to try first

`data/sample/matches_sample.ndjson.gz` holds 1,000 real Phantom+ matches (200 each from
Oct 1, Oct 15, Nov 1, Nov 15 and Dec 1, 2026). Its cleaned tables are already in
`data/sample_clean/`. To re-create them:

```
python scripts/clean.py --files data/sample/matches_sample.ndjson.gz --out data/sample_clean
```

## Data notes

- **Shop items vs abilities:** the raw item log mixes both; `clean.py` splits them using the item list.
- **Upgrades:** buying an item that builds from a component "sells" the component in the same second.
  Those rows are marked `end_state = upgraded`, not sold.
- **Souls between snapshots:** souls are only recorded every 3 minutes. The raw `net_worth_at_buy`
  field is the previous snapshot's value, not souls at the moment of purchase, so it is not used.
- **Damage type:** the main download has total damage taken only; the bullet / ability split comes from the extras step.
- **Patches:** tagged from the date in each patch note's title, because notes are often posted late.
  The patch list may miss some small updates.

Data source: [Deadlock API](https://deadlock-api.com) (community-run, not affiliated with Valve).

- **Buildings leak (fixed 2026-12-14).** The API reports `destroyed_time_s = 0` for buildings that
  were never destroyed. The first `build_examples.py` counted those as destroyed at second 0. They
  are mostly the winner's surviving buildings, so `buildings_taken` / `buildings_lost` told the
  models who would win: a state-only win model reached AUC 0.98 in the first 10 minutes, and 0.69
  after the fix. `build_examples.py` now ignores zero times, and `scripts/fix_buildings.py`
  repairs existing example files in place (it gives exactly what a rebuild gives). Models trained
  before the fix (gbm, gru_ctx and all transformer variants) are retrained by
  `run_counter_value.bat`. The baselines and the sequence-only GRU never used these columns.
