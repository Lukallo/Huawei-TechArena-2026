# Fresh-eyes pass 3 (Sonnet): nothing reaches +0.001

Premise taken as given: gap = estimation efficiency. Question: can better estimation of user taste, item vectors and no-click propensity gain +0.001 global AUC?
Checks used day-4-split validation outputs already on disk (data/pt2tsx24_*: 479,280 rows, 47,928 events, labels only after the cutoff; base global AUC 0.81292). Scratch scripts are outside the repo.

## Ideas, first-principles size, verdict

| Idea | Rows / users it changes | Plausible gain | Verdict |
|---|---|---|---|
| Posterior-predictive vs plug-in score | Mostly users with <=3 events or short history (about 35% of events, AUC 0.75-0.78 vs 0.82-0.85 for heavy). Effect is a monotone shrink of each user's score toward item popularity. | Within-event ranking unchanged by pure shrink; only cross-event ordering moves. Bounded by C below: <= 0.0002 | Dead. The GBDT already ingests sph_kappa, post*, u_imp, h_len, so it learns the shrink. |
| Empirical-Bayes confidence calibration across evidence levels | Same low-evidence users | Measured (check C) | Dead, -0.00002 |
| Variational / EM joint fit | Users and items with thin evidence | Joint MAP gave +0.0007 on the twin. VB adds covariances, which feed idea 1. Not additive with a 12-family blend. | <= 0.0003 after blending. Not worth the build. |
| No-click events as taste evidence | 37% of events (all-zero slates) | The MNL with outside option and the WALS skip-weights already use them as negatives. Only new info would be a better propensity (check D). | Done already |
| Semi-supervised use of eval slates | 529k rows, +7.7% impressions, no labels | Exposure is taste-blind, so slate contents carry no taste information. Histories of eval users are already used. | Zero |
| Item-side shrinkage / hierarchical prior | rare items | C6 in pass 2 (near-isotropic, nothing to shrink to) plus twin lab ceiling +0.004 AUC even with true users | Dead |

## Check C: evidence-stratified recalibration of the final model (idea 2, and the output-level ceiling for idea 1)
Model: pt2tsx24 LightGBM validation prediction. Events binned by train impressions of the user (u_imp: 0, 1-9, 10-29, 30-59, 60-99, 100-199, 200+). Per-bin affine recalibration of the logit, fitted on one random half of events and applied to the other (2-fold cross-fit), global AUC on all rows.
- Fitted slopes 0.92-1.07, intercepts -0.16 to +0.17 (a single bin outside +-0.1). The model is already calibrated per evidence level.
- Global AUC 0.812925 -> 0.812908 (-0.00002).
- Per-bin AUC rises with evidence: 0.747, 0.785, 0.822, 0.845, 0.854, 0.841, 0.843. That is the information ceiling, not a calibration error.
So any posterior-predictive or EB scheme that acts only through confidence-shrinking is already captured. Its headroom is ~0.

## Check D: how much extra has-click (propensity) information is worth
The model's own event-level has-click AUC (sum of p) is 0.672. I added to the final logits an event-level offset w*(s - mean s) where s = hasclick + noise (independent of the model, w fitted in-sample, 1 parameter). That is a sensitivity curve, not a usable signal (it uses the label of the event, so it is an oracle-with-noise).

| signal event-AUC for has-click | global AUC gain |
|---|---|
| 0.597 | +0.0016 |
| 0.634 | +0.0028 |
| 0.682 | +0.0051 |
| 0.761 | +0.0105 |
| 1.000 | +0.076 |

Reading: a genuinely new, independent propensity signal with event-AUC of about 0.58 would give +0.001. But pass-2 C7 found the per-user P(any) signal is saturated: own-rate reliability R2 0.34, all covariates 0.38, and extra covariates add +0.00002. Estimation improvements (better shrinkage of the same counts) can move R2 by perhaps 0.01, which corresponds to an independent-signal AUC of roughly 0.52 and a gain around 0.0003 at most, and the GBDT already shrinks these counts. Propensity is where gain per unit of information is highest (large between-event component: global 0.8129 vs within-event 0.8043), but no unused information source exists.

## Verdict
Nothing plausible reaches +0.001 on estimation alone. Largest single item is propensity (Check D) at <= 0.0003 realistically; posterior-predictive and EB calibration are measured at 0 to -0.00002; VB/EM <= 0.0003 and not additive with the blend. If the leaders really are +0.0014 to +0.0035 ahead, the likeliest explanations are variance in the public/private split (the eval AUC standard error with about 33k positive events is roughly 0.002 (Hanley-McNeil style estimate, not measured here; paired differences between models are much tighter)) or a model class we have not built, not better posterior handling.
