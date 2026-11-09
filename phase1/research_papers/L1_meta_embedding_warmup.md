# Warm Up Cold-start Advertisements: Improving CTR Predictions via Learning to Learn ID Embeddings (Meta-Embedding)
- **Authors / venue / year:** Feiyang Pan, Shuokai Li, Xiang Ao, Pingzhong Tang, Qing He / SIGIR 2019 / 2019
- **URL:** https://arxiv.org/abs/1904.11547
- **Topic lane:** 1 cold-start
- **Licence / PDF stored:** link only
## 3-line takeaway
1. Keeps the base CTR model frozen and trains a small generator that outputs an initial ID embedding from side features, with a two-phase meta loss: loss on the first mini-batch of the new ID (cold phase) plus loss after one gradient step on that batch (warm phase).
2. The initial embedding is therefore optimised to be both good at n=0 and *fast to adapt* with a few examples — explicitly the 0–2 interaction regime.
3. Reported gains on three CTR datasets are concentrated in the cold and early-warm phases; later-phase accuracy is unchanged.
## Relevance to our problem
Written for cold ads, but symmetric for cold users. We have no side features, but we have a better input for the generator: the item taste vectors of the user's first 1–2 clicks and their timestamps. The "warm-up after one gradient step" objective is a learned, non-linear version of our Bayesian MAP update, tuned specifically for the n=1,2 regime that is hurting us, and it plugs into any of our frozen models (the MNL slate transformer or SASRec user embedding).
## Testable in ≤3 h on our features?
**yes.** How: freeze the trained MNL slate transformer / SASRec; add a generator g(mean item taste of first clicks, log n, hour-of-day) -> user embedding; train g with the two-phase loss on warm training users with histories truncated to K in {0,1,2} (K=0 uses only the global mean). Replace the user embedding for eval users with n<=2 by g(.) (after the one-step warm-up on their observed clicks) and re-score. Export as a new blend member and a feature. About 1.5 h coding, <30 min training.
## Expected effect on global AUC and risk
Thin-slice +0.003–0.008 for the sequence models, global +0.0001–0.0004 via blend. Risk: medium — effect depends on the MNL transformer's user-embedding pathway being the bottleneck; if the transformer already attends only over history items (no explicit user ID), the generator has nothing to replace and the test is moot.
