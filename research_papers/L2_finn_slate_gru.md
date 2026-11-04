# Dynamic Slate Recommendation with Gated Recurrent Units and Thompson Sampling (+ FINN.no Slates dataset)
- **Authors / venue / year:** Simen Eide, David S. Leslie, Arnoldo Frigessi (FINN.no / Univ. Oslo / Lancaster) / arXiv 2104.15046, Data Mining and Knowledge Discovery 2022; dataset paper arXiv 2111.03340, RecSys'21 / 2021–2022
- **URL:** https://arxiv.org/abs/2104.15046 (model) ; https://arxiv.org/abs/2111.03340 (dataset)
- **Topic lane:** 2 slate/exposure
- **Licence / PDF stored:** link only

## 3-line takeaway
1. Click in a slate = categorical over the shown items **plus a no-click item (index 0)**; item utility = exp(-||z_t - v_item||) (negative Euclidean distance between user state and item vector), no-click has a user-independent bias (depends only on how far the user scrolled).
2. User state z_t is a GRU hidden state updated **only on clicks** (no-click leaves state unchanged); the initial state for new users is amortised as a decaying weighted average of clicked-item vectors; items get hierarchical priors v_item ~ N(μ_group, σ²) so low-traffic items borrow strength from their group.
3. Slate likelihood (exposure-aware) vs all-item likelihood: the GRU slate model had better test log-likelihood; the simple linear-drift state had the best hit-rate; online, all-item likelihood won on CTR but slate likelihood won when search slates were under-represented. Real-world FINN data: slate length 10.1, no-click 76% before down-sampling.

## Relevance to our problem
Structurally the same data as ours (10-item slates, click/no-click, ≤20 click history, items in ~hundreds of groups) and the model is essentially what we think the organiser simulated. Two actionable points: (a) item vectors shrunk toward a *group mean* with a learned group variance — our MAP item vectors in R^8 for thin items should be shrunk toward their exposure-group / KMeans centroid, and the amortised cold-user state should be the decayed mean of clicked-item vectors (we have the recency features but not the explicit decayed-mean vector as a user state); (b) Euclidean distance rather than dot product for utility — cheap to test.

## Testable in ≤3 h on our features?
**yes.** How: (1) compute user_state = Σ_k w^k v_{item clicked k-th most recent} / Σ w^k (w ≈ 0.7–0.9) from the ≤20-click history using existing MAP/ALS item vectors; for 0-history users use the global mean; add -||user_state - v_item|| and (user_state · v_item) as GBDT columns plus their slate logsumexp/max/rank; (2) shrink item vectors: v_shrunk = (n·v_item + κ·μ_group)/(n+κ) with κ≈10 by exposure group, recompute the same columns; (3) retrain one LGBM bag and re-blend.

## Expected effect on global AUC and risk
+0.0001 to +0.0004, concentrated on the 1–2-event users (where the decayed-mean state is informative but the full MAP posterior is weak) and on thin items. Risk: low; features are deterministic transforms of existing vectors.
