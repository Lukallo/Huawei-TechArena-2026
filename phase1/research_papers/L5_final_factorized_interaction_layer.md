# FINAL: Factorized Interaction Layer for CTR Prediction
- **Authors / venue / year:** Jieming Zhu, Qinglin Jia, Guohao Cai, Quanyu Dai, Jingjie Li, Zhenhua Dong, Ruiming Tang, Rui Zhang (Huawei Noah's Ark Lab) / SIGIR 2023 short / 2023
- **URL:** https://dl.acm.org/doi/10.1145/3539618.3591988 (code: https://github.com/reczoo/FuxiCTR/tree/main/model_zoo/FinalNet)
- **Topic lane:** 5 Huawei Noah's Ark / Ireland
- **Licence / PDF stored:** link only
## 3-line takeaway
1. Replaces each linear layer by a factorized layer h = (W1 x) * (W2 x) (FM-style Hadamard of two projections); stacking L layers gives interaction degree 2^L.
2. Two FINAL blocks in a two-stream arrangement (FinalNet) top the BARS leaderboard and were deployed at Huawei with business gains; it is the model Huawei itself calls its production default in FuxiCTR.
3. Cheap: parameter count ~2x an MLP, no attention; works on ID-only fields.
## Relevance to our problem
Our weak SASRec and MNL slate transformer use additive concat+MLP heads. A FINAL-style multiplicative head is the simplest way to let the neural models form user x item x exposure-group products that trees already get, and it is the kind of head the organiser's own team would benchmark against.
## Testable in ≤3 h on our features?
**yes.** How: swap the MLP head of the MNL slate transformer for 2 stacked FINAL layers (two Linear projections + elementwise product, then a linear logit); same inputs, same loss; retrain one seed (~1.5 h) and add to the Caruana blend. Also try a 2-layer FINAL head on the dense LightGBM feature matrix as a standalone model (a "DualFINAL on features") to diversify the blend.
## Expected effect on global AUC and risk
+0.0000 to +0.0003 global, mostly through blend diversity; low risk. If the transformer is currently far below LightGBM it may not enter the blend at all.
