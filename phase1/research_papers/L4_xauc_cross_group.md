# The Fairness of Risk Scores Beyond Classification: Bipartite Ranking and the xAUC Metric
- **Authors / venue / year:** Nathan Kallus, Angela Zhou / NeurIPS 2019 (arXiv 1902.05826) / 2019
- **URL:** https://arxiv.org/abs/1902.05826
- **Topic lane:** 4 global-AUC calibration
- **Licence / PDF stored:** link only
## 3-line takeaway
1. Defines the cross-AUC xAUC(a,b) = P(score of a positive from group a > score of a negative from group b); global bipartite ranking loss decomposes into within-group terms plus cross-group terms exactly like the cluster decomposition.
2. Key empirical finding: two groups can have equal within-group AUC yet very unequal xAUC(a,b) vs xAUC(b,a); the asymmetry is caused entirely by the *relative location/scale* of the two score distributions, i.e. by calibration across groups, not by discrimination within groups.
3. Remedy discussed: group-dependent monotone post-processing of scores (shift/rescale per group) changes xAUC without touching within-group AUC.
## Relevance to our problem
Our two groups are cold (0-2 prior events) and warm users. The diagnostic "no level error by stratum" was done with a 1-D logistic on probabilities, which checks the mean but not the *shape* (spread) of the cold-user score distribution relative to warm. xAUC(cold+, warm-) vs xAUC(warm+, cold-) is the direct test of whether cold rows sit too high or too spread relative to warm rows in the global ordering. If xAUC(cold+, warm-) << xAUC(warm+, cold-) beyond what within-group AUCs justify, a cold-specific monotone transform (compress cold scores toward their group median, i.e. the colleague's temperature idea, but applied to the *global* score, not only within-event) is indicated.
## Testable in ≤3 h on our features?
**yes.** How: on validation, compute xAUC(cold+, warm-) and xAUC(warm+, cold-) for the blend and for each member (LGBM bags, MNL nets) separately. Then fit a 2-parameter cold-only transform s' = mu_cold + b * (s - mu_cold) + a (b = global spread of cold scores, a = shift) by maximizing validation global AUC on half A, test on half B. Members may differ: if the MNL's cold scores are wider than LGBM's, rescale (not reweight) the MNL's cold rows before the rank blend. NOTE: activity-conditioned blend *weights* (R174) already lost on public (ALREADY_TRIED.md); this recipe changes per-group *scale*, which rank-averaging is blind to only if applied after ranking, so apply the scale BEFORE the probit-rank/blend step.
## Expected effect on global AUC and risk
Plausible +0.0001 to +0.0004 if the cold/warm spread mismatch exists (likely, since the MNL softmax is trained within-event and the LGBM pointwise, so their cold-row spreads differ). Risk: low; 2-3 parameters fit on 260k rows; overfit of the order 1e-5.
