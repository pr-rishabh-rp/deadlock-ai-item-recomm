# References (working list)

Papers to cite in the thesis, grouped by how they relate to this project. Check the final
bibliographic details (pages, proceedings names) on the publisher's page before submitting.

## Directly replicated / extended

**Dallmann, A., Kohlmann, J., Zoller, D., & Hotho, A. (2021). Sequential Item Recommendation in the MOBA Game Dota 2.**
IEEE International Conference on Data Mining (ICDM) 2021, Auckland, New Zealand, 7-10 December 2021
(IEEE Xplore document 9679858). arXiv:2201.08724. https://arxiv.org/abs/2201.08724
- What we take from it: the task (predict the next purchase from the items bought so far), the GRU
  model (`train_seq.py --model gru`), the baselines (most popular, Markov chain) and the metrics
  (Recall@k, NDCG@k). Their best model, the GRU, reached Recall@3 0.7363 on Dota-350k (about 349,000
  ranked matches from one patch).
- What we extend: they used the purchase sequence only and listed match context (hero, teammates'
  items, game time) as future work, and noted their data came from a single patch. We add the full
  game context (`gru_ctx`, the Transformer) and test on later days than we train on, across patches.

## Item recommendation in MOBA games (related work)

**Looi, W., Dhaliwal, M., Alhajj, R., & Rokne, J. (2019). Recommender System for Items in Dota 2.**
IEEE Transactions on Games, 11(4), 396-404.
- Early item recommendation for Dota 2; Dallmann et al.
  used its logistic regression as a baseline.

**Araujo, V., Rios, F., & Parra, D. (2019). Data Mining for Item Recommendation in MOBA Games.**
Proceedings of the 13th ACM Conference on Recommender Systems (RecSys '19), 393-397.
https://doi.org/10.1145/3298689.3346986
- Item recommendation for League of Legends; frames item choice as depending on champion role and
  ally / enemy team composition.

**Villa, A., Araujo, V., Cattan, F., & Parra, D. (2020). Interpretable Contextual Team-aware Item Recommendation: Application in Multiplayer Online Battle Arena Games (TTIR).**
Fourteenth ACM Conference on Recommender Systems (RecSys '20). arXiv:2007.15236.
- Transformer-based, team-aware item recommendation for League of Legends; found both the
  Transformer and the team context essential. Basis for our team-aware Transformer.

**Araujo, V., Salinas, H., Labarca, A., Villa, A., & Parra, D. (2022). Hierarchical Transformers for Group-Aware Sequential Recommendation: Application in MOBA Games (HT4Rec).**
UMAP '22 Adjunct Proceedings (30th ACM Conference on User Modeling, Adaptation and Personalization),
293-301. https://doi.org/10.1145/3511047.3537667
- Closest to our Transformer: combines the purchase sequence with context from all players on Dota 2
  and beats sequential baselines. A counterpoint to Dallmann et al.'s finding that the GRU beat
  Transformer-based models.

**Koliçi, A. (2026). Reducing Frustration in New and Novice Players in Competitive Games: An AI Assistant for League of Legends Itemization.**
Master's thesis, Utrecht University.
https://ics-gmt.science.uu.nl/sites/default/files/2026-05/Thesis_Report_AnestiKolici.pdf
- Item recommendation (Deep Q-Network) with LLM explanations, evaluated in a 54-player user study.
  Cite if the thesis discusses explanations or player studies.

## Methods

**Hidasi, B., Karatzoglou, A., Baltrunas, L., & Tikk, D. (2016). Session-based Recommendations with Recurrent Neural Networks (GRU4Rec).**
ICLR 2016. arXiv:1511.06939.
- The GRU recommender that Dallmann et al.'s GRU (and ours) is based on.

## Win prediction (stage 2: re-ranking by win chance)

**Hodge, V. J., Devlin, S., Sephton, N., Block, F., Cowling, P. I., & Drachen, A. (2021). Win Prediction in Multi-Player Esports: Live Professional Match Prediction.**
IEEE Transactions on Games, 13(4), 368-379. https://doi.org/10.1109/TG.2019.2948469
- Live win prediction in Dota 2 from in-game state (up to 85% accurate after 5 minutes).

**OpenAI et al. (2019). Dota 2 with Large Scale Deep Reinforcement Learning (OpenAI Five).**
arXiv:1912.06680.
- Used a learned win-probability predictor to choose heroes in the draft: a precedent for ranking
  choices by predicted win chance, as our stage 2 does.

## Data

**Deadlock API** (community-run, not affiliated with Valve). https://deadlock-api.com
- Source of all match data (REST API; the data dumps describe the same database).
