# FinalMLP: An Enhanced Two-Stream MLP Model for CTR Prediction
- **Authors / venue / year:** Kelong Mao, Jieming Zhu, Liangcai Su, Guohao Cai, Yuru Li, Zhenhua Dong (Renmin Univ. + Huawei Noah's Ark Lab) / AAAI 2023 / 2023
- **URL:** https://arxiv.org/abs/2304.00902 (code in FuxiCTR model_zoo/FinalMLP)
- **Topic lane:** 5 Huawei Noah's Ark / Ireland
- **Licence / PDF stored:** link only
## 3-line takeaway
1. A well-tuned pair of plain MLPs (DualMLP) already matches DeepFM/DCNv2; FinalMLP adds (a) per-stream feature gating conditioned on user-side vs item-side features (weights 2*sigmoid in [0,2]) and (b) a k-head bilinear fusion o1'W o2 of the two stream outputs.
2. Gains are small but consistent: +0.07 (Criteo), +0.09 (Avazu), +0.22 (MovieLens-1M, ID-only user/item/tag data), +0.14 (Frappe) AUC points over DualMLP; Huawei treats 0.1 AUC-pt as significant.
3. Key message: on pure-ID data the explicit bilinear "user-stream x item-stream" term is what buys the extra AUC, not deeper feature-interaction stacks.
## Relevance to our problem
Our data is ID-only (user, item, time, last-20 clicks) which is exactly the MovieLens-style regime where FinalMLP shows its largest gain. Our MNL slate transformer and LightGBM already learn user x item interactions implicitly; what we lack is an explicit low-rank bilinear user-history x item term for thin users, where the gradient-boosted trees have too few rows to carve the interaction.
## Testable in ≤3 h on our features?
**yes.** How: add to the LightGBM feature set the explicit bilinear scores that FinalMLP's fusion computes: (i) dot(mean-of-last-k-click item-vectors, candidate item-vector) for k in {1,3,20} using our existing 8-d MAP item vectors; (ii) the same with the ALS vectors; (iii) a "gated" variant where the history vector is weighted by recency (exp(-dt/tau)). For cold users (0 prior clicks) feed the exposure-group prior vector instead. These are 6-9 dense columns; retrain the existing bag (~1 h). Alternatively re-train the MNL slate transformer with a 2-stream head (history-stream, candidate-stream) and bilinear fusion instead of concat+MLP (~2 h).
## Expected effect on global AUC and risk
+0.0001 to +0.0004 global if the bilinear dot features are not already duplicated by the posterior-taste features; near-zero risk (features are cheap, trees ignore them if useless). Main risk is redundancy with the existing Bayesian posterior-taste dot product.
