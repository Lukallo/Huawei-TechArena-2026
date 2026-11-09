# fable-A (4 Nov 2026, 12:30-): generator facts from raw train.npz, fresh eyes

Setup for every test: crude item vectors = SVD-9 of the sqrt-degree-normalised log1p(click) user x item matrix using
clicks < cut (train click rows + history entries, deduped), **mean item vector subtracted, then unit-normalised**
(uncentred vectors carry a common component of norm 0.55 that inflates every within-slate similarity feature);
user vector = unit Rocchio over the event's history items; 10-way conditional logit on clicked events (60/40
train/test split, L-BFGS), within-AUC = mean rank of the clicked item among its 10. Scripts in
research_notes/fableA_scripts (common.py holds the loaders; rows are grouped in blocks of 10 ordered by TIME and
block b is NOT event b — use rows_of(evs) / hc[event]).

## Facts I can stand behind

| # | question | result | where |
|---|---|---|---|
| 1 | per-user outside constant? | YES: per-user has-click excess sd 0.137 (users with >= 10/20/40 events), empty-history 0.429, h_len gradient 0.58 -> 0.65, P(click | prev click) 0.660 vs 0.575, user's pre-C4 rate predicts val has-click at AUC 0.598 | hasclick2.py |
| 2 | has-click depends on the slate? | YES: crude-S quintiles 0.50 -> 0.73; repeats in slate 0/1/2: 0.60/0.71/0.77 -> 11-way MNL with outside option | hurdle.py |
| 3 | between-event recalibration of P5 | DEAD: P5's event max already has has-click AUC 0.632 (mean 0.560); an honest event-level has-click GBDT (0.67 on confirm) as an offset is -13e-5 on confirm | between.py |
| 4 | popularity feedback in the utility? | NO: clicks-so-far w 0.03 given cos + repeat; impressions / CTR terms ~0 | clogit.py |
| 5 | utility shape in cos | linear (hinge slopes 4.15 flat over deciles); same beta in all time buckets | clogit2.py |
| 6 | IIA violation (slate-mate similarity) | small: mean cos to the 9 mates w -0.47 with centred V (-1.8 uncentred = artefact), within +0.0006, stable over days 2-6 and cutoffs; taste-weighted competition adds nothing | cdm_ctrl.py, cdm_stab.py |
| 7 | taste drift / click age | NO: per-click weight by age 0-6h/6-24h/1-3d/3-7d/7-30d = 0.315/0.317/0.286/0.269/0.240; by history position flat 0.24-0.33; worse than the plain Rocchio | agedecay.py |
| 8 | per-event taste noise (mixed logit) | weak/inconsistent: best sigma 0.2 at C4 (NLL -0.0017, constant across evidence bins), 0.2 at C3 (-0.00027), 0.0 at C2 | mixed2/3.py, sigma_pre.py |
| 9 | per-user sharpness tied to observables | NO: beta by activity / has-click rate / 20-click span terciles within +-3 % | beta_u.py |
| 10 | warm-up click density as a c_u prior | has-click AUC 0.598 -> 0.605 alone, g = 0 on P5 | warmrate.py |
| 11 | exposure taste-targeted? | weakly, statically: shown non-repeat items mean cos 0.048 to u_hat vs 0.006 for impression-weighted random items; same for recent vs old history clicks and for every gap since the last click (not persistence) | expo.py |
| 12 | skips as evidence | user's skip-mean direction w -0.56 given the click Rocchio (within +0.004, grows with skip count) although corr(click-Rocchio, skip-mean) = +0.22 | expo2.py |
| 14 | eval slates vs val / d6 slates (label-free) | identical: repeat share 0.0254 vs 0.0250 / 0.0257, taste tilt 0.042 vs 0.048 / 0.044, max cos 0.591 vs 0.599 / 0.593, popularity quantile 0.660 all; only item-CTR sd is lower at C7 (better estimated) | evalshift.py |
| 15 | f24n (f24 + per-event noise sigma 0.2 in the predictive) | DEAD on the real gate (box1): swap vs shipped f24 confirm -0.0000116 (P 0.12), paired vs SIG 0 -0.0000132; d6 +0.000045 | box/fableA_f24n*.py |
| 16 | eval delay tail | 10.6 % of eval events have delay > 69 h (val pool 1.4 %, none > 72 h); they are thin users (h_len 5-7, 2-4 pre-cut events, 8-16 % with no train events) where P5 is ~0.04 weaker; a log-delay or delay>48h event offset on P5 is exactly 0 (P5 is calibrated across delay) | delay.py, delay2.py |
| 17 | cutoff-slope of hand-built within-slate pieces | not measurable with crude vectors: centred taste cos, taste x log-pop, relu(cos)^2 are all <= 0 on the 18-member rank-mean at C3 and at C4 and on P5 | slope2.py |
| 13 | repeat bonus | constant ~0.8-1.2 in utility; count / recency / cos interactions change NLL by <= 0.001 | repeat.py |

## Reading
The mixed-logit (per-event taste noise) idea is closed: crude support was inconsistent across cutoffs and the
real-data gate failed. Eval slates do not differ from val slates, so the P6 / P9 public losses are not composition.

The in-window choice is a clean 11-way MNL in cos with a per-user outside constant, a constant repeat bonus and
static taste; exposure is popularity-driven (var/mean 11.7, static) with a weak static taste tilt. Nothing here
contradicts the twin's spec once the pairing bug is fixed. The gap to the top of the board is therefore not a
missing mechanism in the choice model; it has to be estimator quality or member capacity.
