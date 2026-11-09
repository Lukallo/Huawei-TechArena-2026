# CMML: Contextual Modulation Meta Learning for Cold-Start Recommendation
- **Authors / venue / year:** Xidong Feng, Chen Chen, Dong Li, Mengchen Zhao, Jianye Hao, Jun Wang (UCL + Huawei Noah's Ark Lab) / CIKM 2021 / 2021
- **URL:** https://arxiv.org/abs/2108.10511
- **Topic lane:** 5 Huawei Noah's Ark / Ireland
- **Licence / PDF stored:** link only
## 3-line takeaway
1. Cold-start users (few interactions) are handled by a context encoder that pools the user's few (item, label) pairs into a task vector, which then modulates (FiLM-style scale/shift) a shared base recommender - no per-user gradient steps as in MAML/MeLU.
2. Matches or beats MeLU/MAML on user cold-start with ~10x lower adaptation cost; works for scenario- and user-level cold start.
3. The useful insight for feature engineering: the *interaction between* the handful of clicked items and the candidate matters more than either alone; the pooled context should include negatives (shown-but-not-clicked) too.
## Relevance to our problem
Our thin users have 0-2 prior clicks but many more *exposures* (slates of 10 with no click). CMML's context encoder uses both positive and negative support examples; our features appear to encode only clicks from the last-20-click history. The non-clicked exposures of a thin user are a free, unused signal about what they reject.
## Testable in ≤3 h on our features?
**yes.** How: for each user, build a "negative taste" vector = mean 8-d MAP vector of items shown-but-not-clicked in that user's prior training events (if any), and add features: dot(neg_taste, candidate), dot(pos_taste, candidate) - dot(neg_taste, candidate), and count of prior exposures of this candidate's exposure group to this user without a click. These approximate the FiLM modulation by context. Retrain one LightGBM bag (~1 h). If the posterior-taste feature already uses non-click exposures as negatives, this is already covered and should be skipped.
## Expected effect on global AUC and risk
+0.0001 to +0.0004 global if non-click exposures are not already used; low risk. Note eval rows are each user's FIRST post-cutoff event, so the prior exposures come from the training window only - no leakage.
