# OTTO Multi-Objective Recommender System (Kaggle 2022/23): co-visitation candidate generation + GBDT re-ranking (1st-10th place write-ups; Deotte "Candidate ReRank" baseline)
- **Authors / venue / year:** Kaggle community (Chris Deotte / NVIDIA baseline; top-10 write-ups incl. 5th and 6th place posts; Fedorov silver write-up); 2023. Related academic comparison: "Industry Insights from Comparing Deep Learning and GBDT Models for E-Commerce Learning-to-Rank", arXiv 2507.20753.
- **URL:** https://www.kaggle.com/competitions/otto-recommender-system/discussion/382975 (1st) ; https://www.kaggle.com/c/otto-recommender-system/discussion/384120 (6th, single model) ; https://www.kaggle.com/competitions/otto-recommender-system/discussion/382802 (5th) ; https://github.com/Fedorov-Artem/kaggle_OTTO/blob/main/README.md
- **Topic lane:** 3 challenge solutions
- **Licence / PDF stored:** link only

## 3-line takeaway
1. Co-visitation matrices are built with (a) a short time window between the two events (minutes, or <=20 events apart), (b) time-decay weights favouring recent events in the session, (c) direction (item A then B vs B then A), and (d) a type-weighted variant; multiple matrices with different windows are used as *separate* features, not merged.
2. The strongest ranker features (5th place: "associations between candidates and items already seen in the session gave the largest gain") are aggregations of co-visitation weight between the candidate and *each* history item: sum, max, weighted-by-recency sum, count of history items with non-zero co-visitation, and the **rank of the candidate within the candidate set** on each of these.
3. Ranker = LightGBM LambdaRank grouped by session; one group per session with ~50-100 candidates; negatives downsampled; several seeds/folds rank-averaged. A 16th-place write-up found LambdaRank beat binary LightGBM, CatBoost binary and YetiRank on the same features.

## Relevance to our problem
We have "co-occurrence" features but likely only one window and one aggregation. For users with 1-2 prior clicks, the only personal signal is the co-visitation between those 1-2 items and the 10 candidates, so making this feature *rich* (several windows, directional, recency-weighted, max vs sum, and within-slate rank) is the most direct lever on the cold segment. Since the data are simulated with latent taste vectors, item-item co-click weights are a noisy estimate of taste-vector dot products and will be sharpest for popular items -- normalizing the co-visitation count by item popularity (cosine / lift style) matters.

## Testable in <=3 h on our features?
**yes.** How: Build three co-click matrices from train clicks only: (i) same-user consecutive clicks within 1 h, (ii) same-user any-pair within 1 day, (iii) same-user any-pair whole week, each in raw count, lift (count / (pop_a * pop_b)) and cosine form; directional for (i). For each candidate row compute over the user's <=20 history clicks: sum, max, recency-weighted sum (exp decay with half-life 1 day), and count>0 -- then add within-slate rank and value-minus-slate-max for the max and the recency-weighted sum. ~40 columns; sparse matrix ops over ~687k events run in minutes. Also add a LambdaRank LightGBM bag grouped by event_id.

## Expected effect on global AUC and risk
If our current co-occurrence feature is single-window/undirected: +0.0003 to +0.0010 globally, concentrated on 1-2-event users (the 0-event users gain nothing). Within-slate ranks on these features add a further small gain on heavy users. Risk: low; must compute matrices from train-only clicks and, for train rows, from clicks strictly before the event (or accept slight leakage mitigated by the LightGBM time-split CV we already use).
