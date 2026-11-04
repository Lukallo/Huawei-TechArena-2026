# Fresh eyes, round 1 (outside expert, 4 Nov)

Work dir for scripts and columns: `fe/` (untracked). Quick screening gate `fe/qgate.py` = same protocol as
`r8_gate.py` (4 event folds x 2 seeds, w by grid on training folds) with a coarser w grid (21 rider / 13 family points).
All numbers are on the VAL_DAY=4 split against `box2_PROBE_P5_va.npy` (AUC 0.81935) unless stated.

## My model of the generator (formed before reading any team notes)

Built from the data only:

| Observation | Number | Reading |
|---|---|---|
| Row order inside an event | CTR 0.0625-0.0632 at all 10 positions | no position effect |
| P(event has a click) | 0.629; flat over tb (0.627-0.632), dt, day, hour | no context effect on the outside option |
| User any-click rate on days 0-3 predicts days 4-6 | event AUC 0.619 | user-specific outside utility |
| Slate contains 0/1/2/3 items from the user's history | P(any) 0.61/0.72/0.78/0.84 | outside option competes with slate utility: MNL with an outside good, not "coin then choose" |
| Candidate already in history | CTR 0.29 vs 0.057; 12% of clicks are repeats | repeat consumption |
| Slate overlap between consecutive events of one user | 0.036 items vs 0.003 random | slates mildly personalised |
| Slate candidates vs popularity-sampled items, similarity to user history centroid | AUC 0.535 | the logging policy is only weakly taste-targeted |
| Item CTR (pre-cutoff) | standalone 0.527; true item sd ~0.013 vs binomial 0.016 | small item bias |
| Item x time-bucket, item x day-type, item trend over days | gate +0.000000 / -0.000014 | no item-context effect |
| Click-matrix spectrum (deg-normalised SVD) | 9 near-equal values 0.534-0.543, then decay to the 0.45 noise floor by ~25 dims; null 0.43 | ~10 equal-weight directions plus weaker ones: low-dim taste space |
| Similarity of candidate to history click at lag 1 vs lag 20 | within AUC 0.625 vs 0.626 | no taste drift inside the 20-click window |
| Same time-bucket history clicks vs other-bucket (equal counts) | 0.669 vs 0.665; same dt 0.671 vs 0.669 | at most a tiny context-dependent taste |
| Centroid vs max / log-mean-exp kernel over history items | centroid 0.720 > lme5 0.717 > max 0.685 | single taste vector per user, not multi-interest |

So: utility(u, i) = kappa * <u, v_i> + small item bias + repeat bonus; choice = MNL over 10 candidates + a
user-specific outside option; stationary user vectors; no position or context effects. That is a sphere/MNL model,
which matches what the base already looks like (well calibrated in every segment below).

## Per-segment residuals of P5 (val, isotonic-calibrated mean p vs mean y)

P5 is calibrated in every segment I checked (|y - p| < 0.002 except tiny bins), so linear riders on segment
features cannot gain. AUC inside the segment is where it is weak:

| Segment | rows | AUC |
|---|---|---|
| history length 0 (no clicks ever) | ~4% of events | **0.583** |
| history length 0-3 | 45k | 0.729 |
| history 19-20 | 187k | 0.846 |
| no pre-cutoff event (new user) | 2,860 events | 0.750 |
| first post-cutoff event on day 5-6 (infrequent users; weekend) | 128k | 0.800 vs 0.826 on day 4 |
| candidate item with 0-6 pre-cutoff clicks | 45k | 0.762 vs 0.845 for 51+ |
| last click > 116 h ago | 59k | 0.776 |
| time bucket 3 vs 0 | | 0.809 vs 0.830 |

Event level: P5's event AUC for "any click" (sum of exp score) is 0.672; within clicked events P5 puts the click
first 39.7% of the time, within-event AUC 0.807.

## Tests (gate = mean delta AUC, positive folds of 8, median w, standalone AUC)

| # | Hypothesis | Column | Gate |
|---|---|---|---|
| 1 | user outside-option rate not fully used | logit shrunk any-click rate, k=1/5 | -0.000005 / -0.000004, 0/8 |
| 2 | repeat impressions | count of earlier impressions of the item to the user | -0.000007, 0/8 |
| 3 | shown-before-never-clicked | flag (CTR 0.092 vs 0.060) | (r8_gate, see CANDIDATES) ~0 |
| 4 | impression-SVD taste (slates as taste evidence) | sim to user's impression centroid / slate centroid / history centroid in impression space | +0.000000 / -0.000019 / -0.000020 |
| 5 | item x context CTR | tb, dt | -0.000014 / +0.000000 |
| 6 | item trend | last-day item CTR vs earlier | +0.000000 |
| 7 | nested-logit cannibalisation | similarity-weighted share of competitors (click-SVD16) | **+0.000033, 6/8, w -0.015** (sign as predicted, small) |
| 7b | same, SVD32 / max similarity | | +0.000006 5/8; -0.000017 |
| 8 | stacked LightGBM on 24 first-order features + base as init score | | OOF AUC 0.8176 vs 0.8194 (overfits; nothing left in first-order features) |
| 9 | multi-interest kernel | max / lme over history sims | all <= 0 |
| 10 | state dependence of the outside option | previous event clicked / decayed last 5 | +0.000000 / -0.000015 |

