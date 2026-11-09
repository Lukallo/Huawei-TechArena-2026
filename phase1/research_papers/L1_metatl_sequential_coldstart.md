# Sequential Recommendation for Cold-start Users with Meta Transitional Learning (MetaTL)
- **Authors / venue / year:** Jianling Wang, Kaize Ding, James Caverlee / SIGIR 2021 (short) / 2021
- **URL:** https://arxiv.org/abs/2107.06427
- **Topic lane:** 1 cold-start
- **Licence / PDF stored:** link only
## 3-line takeaway
1. Frames cold-start sequential recommendation as few-shot: a user with K in {1,2,3} interactions is a task; the model meta-learns item-to-item *transition* patterns (translation-based, TransE-style: e_next ≈ e_prev + r_u) from warm users and adapts r_u per user from the K transitions.
2. Because transitions are item-pair level, a user with 2 clicks already yields one support transition; with 1 click the global transition prior is used.
3. Beats SASRec/GRU4Rec-style baselines specifically on K=1,2,3 cold users; the authors note sequence models trained on long histories underperform on short ones.
## Relevance to our problem
Our weak SASRec is weak precisely because training sequences are long and eval users are short. MetaTL says: train on artificially truncated histories (K=1..3) and model the *transition* from the last click, not the whole sequence. Our co-occurrence features already capture item->item transitions globally; MetaTL adds a per-user shift r_u, which in a latent-taste simulation is tiny — so the practical lesson is the training-distribution match (truncate histories), not the translation module.
## Testable in ≤3 h on our features?
**yes (as a training-protocol change), no (full MetaTL).** How: retrain our existing SASRec / MNL slate transformer with history-length dropout: for each training event, with p=0.5 keep only the last K~Uniform{0,1,2,3} prior clicks (matching the eval cold-slice distribution). Re-export its score as a blend member; also add a "last-click -> candidate" transition feature = co-occurrence(last clicked item, candidate) / exposure(candidate), restricted to lag-1, if not already present. Evaluate on holdout thin slice.
## Expected effect on global AUC and risk
Thin-slice +0.002–0.006 for the sequence models; global +0.0001–0.0003 via blend. Risk: low — pure data-augmentation change, cannot hurt the blend if Caruana weights are re-fit; gain may be small because LightGBM co-occurrence features already carry lag-1 transitions.
