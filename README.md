# Deadlock Item Recommender

**Game-state-aware item recommendation for Valve's *Deadlock*.**
Given the exact state of a match, it suggests the next item a high-rank player would buy.

> Playing Graves, 14 minutes in, 3,000 souls behind a fed Haze, with your current build:
> what do Phantom-and-above players buy next?

This was my final project for the Artificial Intelligence course at NYU. As far as I know, it is
one of the first machine-learning item recommenders for Deadlock.

---

## Results

Tested on **4.39 million purchase decisions** from 8 days of matches the models never saw:

| Model | Top-1 | Top-3 |
|---|---|---|
| Most popular items | 4.2% | 8.8% |
| Markov chain (what usually comes next) | 29.6% | 51.4% |
| GRU on purchase order only (replication of [Dallmann et al., 2021](https://arxiv.org/abs/2201.08724)) | 34.9% | 57.1% |
| XGBoost with game context | 48.0% | 72.1% |
| GRU with game context | 49.1% | 72.9% |
| **Team Transformer + threat (this project)** | **50.0%** | **73.8%** |

Game context matters most. It adds about 17 points over the order-only GRU, and the context
models hold their accuracy much better than the baselines as the match goes on.

## How it works

**Data.** 218,927 ranked matches at Phantom rank and above, from the 72 days after the
*City Never Sleeps* update (Sep 30 to Dec 10, 2026), downloaded from the community
[Deadlock API](https://deadlock-api.com). Every purchase becomes one training example: the full
game state at that moment, labelled with the item actually bought. That gives 41.5 million
examples, split by date into train / validation / test.

**Model.** A two-stage Transformer:

```
buyer's purchases so far ──► causal Transformer (SASRec-style) ──┐
                                                                  ▼
buyer · 5 allies · 6 enemies · game state ──► team Transformer (13 tokens attend to each other)
   (hero + current items + souls, level,                          │
    kills, deaths for every player)                               ▼
                                                     score for each of 250 items
```

It builds on the team-aware recommenders TTIR and HT4Rec from League of Legends and Dota 2
research. What's new is the live in-match state: every player's items, souls and threat at the
moment of purchase. It has 2 + 2 layers, width 128, and 1.16M parameters.

**Counter study.** Can match outcomes show which items *counter* which heroes, such as
Knockdown against Vindicta? Using Valve's own in-game shop filters as the candidate counters, a
cross-fitted win model with placebo controls shows that they **can't**. An item's link to
winning depends as much on a hero being an *ally* as an *enemy*, and players buy counters
because a hero is already winning. Counter recommendation therefore needs knowledge of what
items and abilities do. That's the next step for this project.

## Repository layout

```
scripts/      download, clean, build examples, train and evaluate (all Python)
results/      metrics (JSON/CSV) for every model, plus the counter analyses
data/assets/  item and hero lists, Valve's shop filters, and screenshots of them
report/       the final report (PDF) and its figures
```

`data/`, `logs/` and `models/` are not in the repo; they are several GB. Trained models are
attached to the [Releases](../../releases) page.

## Reproduce

Needs Python 3.10+, a CUDA GPU for the neural models, and some tens of GB of free disk space.

```bash
pip install -r requirements.txt
pip install torch --index-url https://download.pytorch.org/whl/cu126

# 1. data (the download can take many hours at the API's free rate limit)
python scripts/download.py
python scripts/download_extras.py
python scripts/clean.py
python scripts/clean_extras.py
python scripts/build_examples.py

# 2. models
python scripts/baselines.py
python scripts/train_gbm.py
python scripts/train_seq.py --model gru                  # Dota 2 replication
python scripts/train_seq.py --model transformer_threat   # best model

# 3. analyses
python scripts/analyze_counters.py
python scripts/compare_counters.py
python scripts/counter_value.py
```

Each step's details and options are in its script's docstring.

## Limitations

- It imitates high-rank players, mistakes included. It predicts what players *do*, not what is
  provably best.
- Souls and damage between the 3-minute snapshots are interpolated.
- It doesn't know what abilities do, so it can't reason about counters yet.

## Acknowledgements

Match data: [Deadlock API](https://deadlock-api.com), a community project not affiliated with
Valve. *Deadlock* is a trademark of Valve Corporation. This project is not affiliated with or
endorsed by Valve. Development was assisted by Claude (Anthropic).
