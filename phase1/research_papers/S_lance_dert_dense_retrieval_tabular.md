# Dense Representation Learning and Retrieval for Tabular Data Prediction (DERT)
- **Authors / venue / year:** Lei Zheng, Ning Li, Xianyu Chen, Quan Gan, Weinan Zhang (SJTU + AWS) / KDD 2023, pp. 3559-3569 / 2023
- **URL:** https://dl.acm.org/doi/10.1145/3580305.3599305 (DBLP: https://dblp.uni-trier.de/rec/conf/kdd/ZhengLCGZ23.html)
- **Topic lane:** snowball from ROK / RIM (backward, level 1: cited by ROK; forward level 1 of RIM)
- **Licence / PDF stored:** link only
## 3-line takeaway
1. RIM retrieves neighbour rows as SPARSE vectors (exact field matches, BM25); DERT replaces this with DENSE retrieval: an encoder maps each row to an embedding (trainable with auxiliary losses), neighbours are the nearest rows in that space, and a retrieval-and-prediction head uses the neighbours' labels to predict the target label.
2. Dense keys let a row find neighbours that share no exact field value but are semantically similar (e.g. two different items of the same latent taste cluster) - the case that matters when IDs are sparse.
3. Consistent improvements over RIM and other baselines on five datasets / two tasks (CTR-style and tabular); it is the bridge between RIM (sparse) and TabR (dense, ICLR 2024).
## Relevance to our problem
We have both kinds of keys for free: sparse (item ids, last-click ids) and dense (ALS / MAP taste vectors, KMeans cluster ids, item vectors). DERT says the dense key should find better neighbours for sparse-ID users; for a 1-click user whose clicked item is rare, exact-match neighbours are few, but neighbours by item-vector distance of that click are plentiful. The actionable part is the hybrid: retrieve by dense distance, aggregate labels like RIM.
## Testable in ≤3 h on our features?
**yes.** How: for a row with candidate j and the thin user's clicked item i, build (a) sparse neighbour set = training samples with candidate j AND last click == i; (b) dense neighbour set = training samples with candidate j whose user's last-click item vector is within the top-m (m = 50) nearest to v_i (precompute the 50-NN list of every item in ALS item space once); features = smoothed label mean for (a), for (b), their counts, and the (b)-(a) difference. Training rows: strictly-earlier timestamps or out-of-fold by user; eval rows: training period only. 4-5 columns, one bag.
## Expected effect on global AUC and risk
+0.0001..+0.0004 global; mostly an improvement in coverage over the sparse RAT/RB-GBDT variant for rare last-click items, so test it as an add-on to those rather than alone. Risk: if items are tightly clustered around ~20 provider vectors, the dense neighbour set degenerates to the exposure-group match already in the features; then the gain is nil but there is no transfer risk.
