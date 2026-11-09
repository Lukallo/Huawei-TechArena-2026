# Retrieval and Distill: A Temporal Data Shift-Free Paradigm for Online Recommendation System
- **Authors / venue / year:** Lei Zheng, Ning Li, Weinan Zhang, Yong Yu (SJTU) / arXiv preprint (v5 Jul 2025) / 2024-2025
- **URL:** https://arxiv.org/abs/2404.15678
- **Topic lane:** snowball from ROK / RIM (forward, level 1: cites RIM, same group as RIM/DERT)
- **Licence / PDF stored:** link only
## 3-line takeaway
1. "Temporal Invariance of Association": with a FIXED search space, the relation between a sample and the retrieved samples (P(x_s | x)) is stable over time even when P(y | x) drifts, so retrieval-based relevance features trained on OLD data transfer to new data while ID-embedding models degrade (PNN gets worse as older data is added).
2. Pool = data older than the d-day window before the test period; query = target's categorical features; BM25 over field matches; top-K aggregated by attention into a relevance logit added to the base model.
3. DNN + retrieval: Taobao 0.6744 -> 0.8633, Tmall 0.8890 -> 0.9446, Alipay 0.7011 -> 0.8455 AUC (retrieval alone gives the bulk; distillation keeps part of it without online retrieval).
## Relevance to our problem
Our eval is each user's FIRST post-cutoff event - a one-step temporal shift, and the recurring failure (val-positive, public-negative) is a transfer problem. This paper's protocol is the leakage-and-shift guard for every neighbour-label feature in this snowball: compute neighbour aggregates from a pool that is strictly OLDER than the rows they are attached to (days 1-5 pool for day 6-7 training rows; days 1-7 pool for eval rows) and never from the same period. It also predicts that neighbour-label features should transfer better than ID-embedding members, which is exactly the property we need for the public split.
## Testable in ≤3 h on our features?
**yes.** How: run any neighbour feature from this lane (RAT-style field-match TE, TabR-style user-kNN, RaSeRec transitions) in two protocol variants: (a) rolling prefix pool (strictly earlier timestamps), (b) fixed older pool (days 1-5 for training rows of days 6-7, train only on days 6-7 rows for that bag; eval rows use days 1-7). Compare half-A -> half-B transfer and the day-7 holdout of each; keep the variant with the smaller val-to-holdout gap. ~1 h on top of the feature build. Also a cheap ablation of the theorem: AUC of the pure neighbour feature on day 7 when the pool is days 1-3 vs days 4-6 - if equal, the association is invariant and the feature is safe.
## Expected effect on global AUC and risk
0..+0.0003 directly (it is a protocol, not a new signal), but it decides whether the +0.0002..+0.0006 of the other lanes transfers to public. Risk: the fixed-older-pool variant halves the training rows available for the bag (days 6-7 only), so use it for feature computation only and still train on all rows with prefix pools if the ablation shows invariance.
