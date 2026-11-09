# OptEmbed: Learning Optimal Embedding Table for Click-through Rate Prediction
- **Authors / venue / year:** Fuyuan Lyu, Xing Tang, Hong Zhu, Huifeng Guo, Yingxue Zhang, Ruiming Tang, Xue Liu (McGill + Huawei Noah's Ark Lab) / CIKM 2022 / 2022
- **URL:** https://arxiv.org/abs/2208.04482
- **Topic lane:** 5 Huawei Noah's Ark / Ireland
- **Licence / PDF stored:** link only
## 3-line takeaway
1. Learns a per-feature-value binary mask via learnable thresholds on the embedding norm (feature-level pruning) plus a per-field embedding dimension via supernet + evolutionary search.
2. Pruned tables are smaller AND slightly more accurate (+0.05 to +0.2 AUC-pt), because the pruned values are predominantly low-frequency IDs whose embeddings are noise; zeroing them is equivalent to falling back to the field bias.
3. Per-field dimension search typically assigns tiny dimensions (1-4) to sparse ID fields and larger to dense, informative fields.
## Relevance to our problem
Our neural models (SASRec, MNL transformer, MF) give every user and item a full embedding regardless of count; for the 26% thin users those embeddings are essentially random, which is why SASRec is weak. OptEmbed's result says: hard-threshold rare IDs to a shared "unknown" embedding (or to the exposure-group embedding) and the model improves.
## Testable in ≤3 h on our features?
**yes.** How: in the MNL slate transformer / SASRec, map every user_id with < m training events (m in {2,3,5}) and every item_id with < 20 impressions to a shared bucket embedding plus an exposure-group (KMeans cluster) embedding; retrain one seed each (~1 h). Check the cold-user slice AUC. In LightGBM, equivalently, set min_data_per_group / cat_smooth higher if user_id is used as a categorical, or drop ID-level categoricals for users below the threshold.
## Expected effect on global AUC and risk
+0.0000 to +0.0003 via better neural components in the blend; low risk, but if the neural models are already far below LightGBM the blend weight may stay ~0.
