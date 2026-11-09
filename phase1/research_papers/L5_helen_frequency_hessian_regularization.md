# Helen: Optimizing CTR Prediction Models with Frequency-wise Hessian Eigenvalue Regularization
- **Authors / venue / year:** Zirui Zhu, Yong Liu, Zangwei Zheng, Huifeng Guo, Yang You (NUS + Huawei Noah's Ark Lab) / WWW 2024 / 2024
- **URL:** https://arxiv.org/abs/2403.00798
- **Topic lane:** 5 Huawei Noah's Ark / Ireland
- **Licence / PDF stored:** link only
## 3-line takeaway
1. Empirically, the top Hessian eigenvalue of a feature's embedding grows with that feature's frequency: frequent IDs sit in sharp minima, rare IDs in flat ones, so one global regulariser over-shrinks rare IDs and under-shrinks frequent ones.
2. Helen is a SAM-style optimiser whose perturbation radius per embedding row is scaled by normalised feature frequency; gains of +0.1 to +0.3 AUC-pt across 7 models on Criteo/Avazu/Taobao.
3. The practical message: regularisation strength for ID parameters should be a function of the ID's count.
## Relevance to our problem
Our cold/thin users (0-2 prior events) are the low-frequency IDs. Our Bayesian posterior-taste features use a single prior strength (pseudo-count) for all users and items, and our ALS/MF uses a single lambda. Helen says the right shrinkage differs by frequency: a count-dependent prior (or a count-dependent lambda in iALS/MF - iALS is "already covered" but frequency-dependent lambda is not) would help exactly the 26% of rows where we lose.
## Testable in ≤3 h on our features?
**yes.** How: (i) recompute the Bayesian posterior-taste and rate features with prior pseudo-count kappa(n) = a + b*log(1+n) instead of constant kappa, grid a in {2,5,10}, b in {0,2,5}, pick by AUC on the cold-user validation slice; (ii) in the ALS/MF fit, use per-user regularisation lambda_u = lambda0 * (1 + c/n_u) (strong shrink for thin users toward the global/exposure-group mean) and re-export the taste dot-product features; (iii) add the raw count n_u and n_i as explicit features if not present so LightGBM can learn the frequency-conditional trust itself. Retrain one LightGBM bag (~1 h).
## Expected effect on global AUC and risk
+0.0001 to +0.0005 global (concentrated on the 0.75-0.79 cold slice; a +0.01 on 26% of rows is ~+0.0025 in slice-weighted terms before dilution). Low risk; requires only feature recomputation.
