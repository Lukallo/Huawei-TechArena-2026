# Not All Relevance Scores are Equal: Efficient Uncertainty and Calibration Modeling for Deep Retrieval Models
- **Authors / venue / year:** Daniel Cohen, Bhaskar Mitra, Oleg Lesota, Navid Rekabsaz, Carsten Eickhoff / SIGIR 2021 (arXiv 2105.04651) / 2021
- **URL:** https://arxiv.org/abs/2105.04651
- **Topic lane:** 4 global-AUC calibration
- **Licence / PDF stored:** link only
## 3-line takeaway
1. Treats each relevance score as a distribution (mean mu, variance sigma^2) obtained cheaply from a stochastic head (MC-dropout-like); shows that scores from different queries are not calibrated against each other and that a softmax over a list is inconsistent across lists of different composition.
2. Risk-aware reranking: final score = mu - b * sigma (b tuned on validation) improves ranking effectiveness; proposes ERCE, a pairwise within-query calibration metric.
3. Companion CIKM 2023 paper (Heuss et al., "Predictive Uncertainty-based Bias Mitigation in Ranking", https://arxiv.org/abs/2309.09833) gives the post-hoc recipe PUFR: mu~ = mu +/- alpha * sigma with group-specific alpha and a cap/floor so within-group order is unchanged; alpha <= 4 works, swept on validation.
## Relevance to our problem
We already have an uncertainty estimate for free: the spread across LightGBM bags and across MNL seeds per row, and it is larger for cold users. Cohen et al. and Heuss et al. give the pointwise rule for turning (mu, sigma) into a single score that is better for a global ranking: penalize uncertain high scores (mu - b sigma) or, symmetrically for AUC, shrink uncertain deviations toward the mean (mu~ = M + (mu - M) * 1/(1 + b sigma)). The group-specific alpha of PUFR maps directly to a cold-user alpha.
## Testable in ≤3 h on our features?
**yes.** How: (1) From existing bag/seed predictions compute per row mu (mean over bags, in logit or probit-rank space) and sigma (std over bags). (2) Score candidates: A) mu - b sigma; B) M + (mu - M)/(1 + b sigma); C) PUFR with alpha_cold != alpha_warm. Sweep b, alpha in {0, 0.1, 0.25, 0.5, 1, 2} on validation half A, check global AUC on half B. (3) Also feed sigma as an extra feature into the per-field calibration of L4_neural_calibration_field_aware. ~45 min, pure numpy on existing outputs.
## Expected effect on global AUC and risk
+0.0000 to +0.0003; bag disagreement is a weaker uncertainty signal than a true posterior but is strongly correlated with history length and item popularity, which is where our loss is. Risk: low; monotone-in-mu-within-sigma transforms cannot destroy within-event ordering much; verify on half B.
