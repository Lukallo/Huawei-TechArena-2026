# Pessimistic Reward Models for Off-Policy Learning in Recommendation (and journal extension "Pessimistic Decision-Making for Recommender Systems")
- **Authors / venue / year:** Olivier Jeunen, Bart Goethals (U. Antwerp; Jeunen later Criteo co-author of 2209.08642) / RecSys 2021 (doi 10.1145/3460231.3474247); ACM TORS 2023 (doi 10.1145/3568029) / 2021–2023
- **URL:** https://doi.org/10.1145/3460231.3474247 (extension: https://doi.org/10.1145/3568029)
- **Topic lane:** snowball from PRR / RecSim (backward, level 1: cited by PRR for the pessimistic reward-model line; Criteo-adjacent off-policy lane (c))
- **Licence / PDF stored:** link only

## 3-line takeaway
1. A reward model P(click | context, action) fitted on logged data suffers the Optimiser's Curse: the actions/users with the fewest observations have the largest positive estimation errors and therefore dominate the top of any ranking by point estimate.
2. Fix: act on a lower confidence bound of the reward, LCB = μ − α·σ, with σ from a closed-form Bayesian posterior (ridge / Bayesian logistic regression) — "pessimism" proportional to posterior variance; gains are largest with limited logging randomisation, few samples and large action spaces.
3. Pessimism changes the *ordering across contexts* (down-weights uncertain contexts), not the within-context order given a shared σ — i.e. it is a cross-user calibration of the score, exactly what a global AUC metric sees and a per-slate metric would not.

## Relevance to our problem
Our gap is 0–2-event users, whose scores have the highest variance; in a *global* AUC their positives and negatives are interleaved with warm users' well-estimated ones. Jeunen & Goethals give the decision-theoretic version of lane A2 (posterior-variance shrinkage): use μ_u,i − α·σ_u,i where σ comes from a cheap closed-form posterior (Bayesian linear model on the user-side features / posterior covariance of the MAP taste vector), rather than from bag variance. For thin users σ is large and roughly constant across the slate, so the shift is user-level (safe); for 0-event users it reduces to a constant offset relative to warm users. Note PRR cites this line because the same pessimism is what makes an MNL-with-outside-option fit from logs safe for rare arms.

## Testable in ≤3 h on our features?
**yes.** How: (1) 1 h: for the Bayesian posterior-taste member, we already have (or can get in closed form) the per-user posterior covariance Σ_u; compute σ_u,i = sqrt(ψ_iᵀ Σ_u ψ_i) per row and build s' = logit(p) − α·σ_u,i with α swept over {0.25, 0.5, 1, 2} on house half A, read half B, per history bin. (2) 30 min: same with σ from the seed/bag spread of the GBDT bag (this is lane A2 — run both and compare). (3) 30 min: apply the pessimistic member in the Caruana blend instead of the plain one; check the 4×4 history-bin block-AUC matrix for whether cold×warm blocks improved.

## Expected effect on global AUC and risk
+0.0001 to +0.0004 on global AUC (the cold×warm cross-blocks carry ≈0.38 of the metric mass; only cross-user ordering changes). Risk: low; overlaps A2 (but gives a parametric σ instead of bag variance, so the two can be compared in the same afternoon). Negative outcome possible if MC-u marginalisation (shipped) already captures the variance effect.
