# KDD Cup 2020 Debiasing track, 1st place (team "aister", Meituan Dianping Search Ads): multi-hop item-to-item graph recall + LightGBM ranking with rare-item boosting
- **Authors / venue / year:** Meituan Dianping Search Ads Algorithm Team (aister); KDD Cup 2020 (Debiasing track, 1/1895); 2020. Secondary write-up: "Debiasing Competition Solution: Multi-hop i2i Graph Modeling for Advertising Recommendation".
- **URL:** https://github.com/aister2020/KDDCUP_2020_Debiasing_1st_Place ; https://www.besthub.dev/articles/debiasing-competition-solution-multi-hop-i2i-graph-modeling-for-advertising-recommendation-eaa559dc382c ; 2nd-tier alternative: https://github.com/xuetf/KDD_CUP_2020_Debiasing_Rush
- **Topic lane:** 3 challenge solutions
- **Licence / PDF stored:** link only

## 3-line takeaway
1. Recall: item-to-item graph where edge weight = co-click count with (a) time-decay on the gap between the two clicks, (b) a direction factor (forward transitions weighted higher than backward), (c) **popularity normalisation** dividing by (deg(a)^alpha * deg(b)^(1-alpha)) to suppress the Matthew effect; then multi-hop (2-hop) random-walk propagation so that items with few direct co-clicks still get scores.
2. Scores from multiple source items in the user history are aggregated by **max-pooling** (not sum), which favours a candidate strongly tied to *one* recent click over one weakly tied to many -- important for short histories.
3. Ranking: LightGBM on recall scores from each channel + item popularity + user activity count; post-processing boosts low-popularity items (the metric rewarded rare-item hits); ensembles of seeds.

## Relevance to our problem
Our eval set is the first post-cutoff event for every user, so many candidates and users are "half-cold". The debiasing recipe -- degree-normalised i2i weights, time-decay, direction, 2-hop propagation, max-pooling across the user's few history items -- is a stronger version of our co-occurrence feature and specifically helps items / users with little data. Max-pooling and 2-hop propagation are the pieces most likely missing from our pipeline; 2-hop is what gives a non-zero personal signal when a cold user's single history item has few direct co-clicks with the 10 candidates.

## Testable in <=3 h on our features?
**yes.** How: from the train click matrix build W = normalised co-click (alpha=0.5, time-decay half-life 12 h, direction factor 0.7 for backward); W2 = W @ W restricted to top-50 neighbours per item. For each candidate row compute max over history items of W[h,c] and W2[h,c], and the recency-weighted versions; add both as raw values and within-slate ranks. Sparse matmul over ~#items^2 is seconds if the catalogue is <100k items. Add to LightGBM bag and retrain; ~1.5 h.

## Expected effect on global AUC and risk
+0.0002 to +0.0006 global, concentrated on users with 1-2 prior clicks (26 % of rows) whose direct co-click signal is sparse; near-zero for 0-event users. Decorrelated enough from our ALS/vMF taste features to also help the Caruana blend. Risk: low-moderate; 2-hop scores are strongly popularity-correlated unless degree-normalised -- keep the normalised form and let LightGBM see raw popularity separately.
