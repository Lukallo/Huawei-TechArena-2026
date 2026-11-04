# Retrieval-Oriented Knowledge for Click-Through Rate Prediction (ROK)
- **Authors / venue / year:** Huanshuo Liu, Bo Chen, Menghui Zhu, Jianghao Lin, Jiarui Qin, Yang Yang, Hao Zhang, Ruiming Tang (Huawei Noah's Ark Lab + SJTU) / CIKM 2024 / 2024
- **URL:** https://arxiv.org/abs/2404.18304 (predecessor: RIM, Qin et al., Huawei+SJTU, KDD 2021, https://arxiv.org/abs/2108.05252)
- **Topic lane:** 5 Huawei Noah's Ark / Ireland
- **Licence / PDF stored:** link only
## 3-line takeaway
1. Sample-level retrieval (RIM): for a target (user, item) retrieve the k most similar logged samples by shared feature values and aggregate their labels/embeddings as extra input - a strong but slow CTR baseline; ROK distils that retrieved knowledge into a neural knowledge base so no retrieval is needed at inference.
2. Both report sizeable gains over DIN/DIEN-type sequence models, especially where the target user's own history is short, because knowledge is borrowed from neighbours.
3. Huawei's own line of work therefore explicitly uses neighbour-user label aggregation as a cold-user remedy.
## Relevance to our problem
Thin users have 0-2 clicks, so user-own-history features are empty; RIM-style retrieval gives them "borrowed" history: find users who clicked the same item (or whose first click is in the same exposure group) and aggregate those users' click rates on the candidate item. We have co-occurrence features but (per the summary) not an explicit neighbour-user label aggregation keyed on the thin user's 1-2 clicks.
## Testable in ≤3 h on our features?
**yes.** How: build a user-kNN target-encoding feature with time-safe computation: for each eval row, take the user's last <=2 clicked items h; retrieve all training users who clicked any item in h (cap 500 by recency); compute (a) their click rate on the candidate item, (b) their click count on the candidate item divided by exposures, (c) the same at exposure-group level; apply Bayesian smoothing with the item's global CTR as prior (pseudo-count 20). For 0-click users use the slate composition itself (the 10 shown items) as the query: retrieve users who were shown the same 20-group slate pattern. Add 3-6 columns, retrain one LightGBM bag (~1.5 h).
## Expected effect on global AUC and risk
+0.0002 to +0.0006 global; this is the highest-expected-value idea in this lane because it targets precisely the cold slice. Risk: target leakage if the neighbour rates are computed including the eval row's own period - must compute from training-period clicks only, and in-fold for training rows.
