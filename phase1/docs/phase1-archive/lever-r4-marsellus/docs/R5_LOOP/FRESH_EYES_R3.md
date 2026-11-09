# Fresh eyes R3 (outside expert, 4 Nov 17:45-20:30 UTC)

Base: data/r8/box2_PROBE_P5_va.npy (val 0.81935). Gate: r8_gate.py rider (probit(rank(base)) + w*z(col)), 4 event folds x 2 seeds.
Scripts in fe3/. Read only INSTRUCTIONS.md, convert.py, r8_gate.py.

## Diagnosis of the base
- Base AUC splits into event-level "any click" AUC 0.673 (sum of sigmoid(b-3)) and within-event rank AUC 0.807.
- Calibration (isotonic) is flat across slices: item popularity, history length, hours since cutoff, prior events, hour, dow: |residual| <= 0.0013.
- AUC falls with hours since cutoff: 0.838 (1-6 h) -> 0.823 (6-24 h) -> 0.793 (>48 h). Staleness is the main weak spot.
- No row-position effect in the CSV order (CTR 0.0625-0.0632 by position). No hidden events: 100% of history clicks after T0 match a train click.

## Hypotheses and tests (rider gate unless noted; delta = mean over 8 folds)
| # | Hypothesis | Test | Result |
|---|---|---|---|
| H1 | A separate event "any click" model (user CTR, gaps, history rate, slate-in-history) adds event-level signal | fe3/evfeat.py + fe3/evmodel.py, LGBM on pre-cutoff events | event AUC 0.617 < base's 0.673; gate -0.000007, 0/8. Dead |
| H2 | Prior impressions of the same (user,item) (seen, seen-not-clicked) | fe3/rowcols.py | seen -0.000004 0/8; clk -0.000003 0/8. Already in base |
| H3 | Item trend (6/24/72 h CTR vs all), hour-of-day item CTR, event features, stacked with base | fe3/resid.py, 4-fold LGBM stack on val | -0.00097 (overfits; no residual signal) |
| H4 | Event-structure transforms of the base (softmax share, logsumexp, gap to 2nd, rank, std) | fe3/bstruct.py | all <= 0, best rank -0.0000 5/8. Base already event-consistent |
| H5 | Time-bucket / day-type specific taste (repeat clicks by same vs other bucket) | fe3/tbprobe.py on all train | same-TB repeat CTR 0.275 vs other-TB 0.283; same-DT 0.288 vs 0.276. No effect |
| H6 | Item CTR is drifting; extrapolate each item's daily log-CTR slope to the event time | fe3/itrend.py | day-change autocorr of item CTR -0.006 (popularity is stationary); slope +0.000002 5/8, slope*tcut +0.000002 5/8, last-day dev -0.000008 0/8. Dead |
| H7 | The recommender's slate reveals the user's current taste: candidate PMI with its 9 slate-mates, co-slate click lift | fe3/coslate.py (pre-cutoff co-impression counts) | pmi +0.000011 6/8 (w<0, standalone 0.482), clk -0.000006 0/8, nonzero-pair count -0.000002 2/8. Noise level |
| H8 | Impression-profile embeddings (tf-idf user x item impressions, rSVD k=32): cand vs user impression profile, vs slate-mates, vs history centroid | fe3/slateemb.py | prof -0.000022 0/8, slate -0.000009, hist -0.000005, rel -0.000018. Dead |
| H9 | Base calibration slope varies by slice (tcut, hlen, nprior, user CTR) | fe3/slope.py, logit(y)~probit(rank b) per bin | slope 1.35-1.39 by tcut, 1.29-1.38 by hlen, 1.32-1.41 by nprior. Small; not pursued |
| H10 | Item->item click transitions (lag 1-3 of history, lift vs independence) | fe3/trans.py | 733k pairs, 722k unique: exact transitions carry no reuse; lag1 -0.000016 0/8, weighted -0.000012 0/8. Dead |
| H11 | User heterogeneity: user repeat-click CTR, novel-item CTR, popularity taste | fe3/uhet.py | repnov -0.000008 0/8; rep, nov <0; popd (-abs(logpop - user mean logpop)) +0.000035 5/8 with w<0; popx +0.000001 7/8. popd sign is odd, reads as a popularity non-linearity |
| H12 | Base mis-specifies item popularity at the extremes | fe3/pop.py | (log clicks - mean)^2 +0.000020 6/8; log clicks +0.000008 4/8; log imps +0.000008; log CTR -0.000003. At most 2e-5 |
| H13 | Hour-scale item bursts (CTR or impression surge in last 2/6/12 h, decayed by hours since cutoff) | fe3/burst.py | all in [-0.000023, +0.000002]. Item side is stationary at hour and day scale |
| H14 | Extended history: union of history arrays over the user's events recovers clicks pushed past the 20 cap | fe3/exthist.py | only 123 val rows have the candidate in the old clicks only (CTR 0.236). Too rare to matter |
| H15 | Non-linear residual scan: LGBM(probit base, f), one feature at a time, 4 event folds | fe3/pairscan.py | base-only LGBM loses 2.8e-4 to the raw base (0.81907 vs 0.81935); best pair +1.9e-4 over that, i.e. still under the raw base. Nothing |
| H16 | Event-conditional recalibration: logistic on probit(base) x event context (hlen, gaps, nprior, user CTR, tcut, ...) | fe3/recal.py | -0.000036 2/8. Dead |
| H17 | User-cluster x item CTR, impressions as negatives (KMeans 30/200 on click-SVD user vectors) | fe3/clusctr.py | k30 -0.000010 0/8, k200 -0.000004..-0.000011 0/8. Dead |
| H18 | Day-6 check of the three small d4 positives (fe3/small.py + fe3/g.py, base data/r8/d6/box5_d6_base_va.npy) | fe3/g.py 6 | lc2 d4 +0.000020 6/8 -> d6 -0.000023 0/8; popd d4 +0.000035 5/8 -> d6 -0.000016 3/8; pmi d4 +0.000011 6/8 -> d6 -0.000010 4/8. None hold |
| H19 | Recency of the last impression of (user,item), split by clicked / not clicked then | fe3/lastshow.py | gapnc -0.000004 0/8, gapc -0.000001 3/8, shown-not-clicked in last 24 h -0.000011 0/8. Dead |
| H20 | Impression-profile embeddings help where history is short (hlen<5 only) | inline, seg_* columns | prof +0.000002 4/8, others <= 0. Dead |
| H21 | User x time-bucket / day-type / 3-hour click propensity (event level) | fe3/utb.py | tb +0.000001 4/8, h3 +0.000001 4/8, dt -0.000008 1/8. Dead |
| H22 | Global time-varying outside option (hour-level event CTR shocks) | inline | hourly event-CTR sd 0.0085 vs binomial 0.0076; hour-of-day profile corr 0.19 between week halves. Noise |
| H23 | The tcut decay comes from stale repeat clicks | inline, isotonic calibration by (in-history, tcut) | repeat rows stay calibrated (y 0.29-0.32 vs p 0.29-0.32) at every tcut. The decay is in novel items: AUC 0.829 (0-6 h) -> 0.778 (>48 h) |
| H24 | The tcut decay is composition, not drift | inline, AUC by tcut inside prior-event bins | nprior 4-9: 0.828/0.827/0.825/0.830, flat. nprior<4: 0.793 -> 0.778, a small slide. Late events come from low-activity users |
| H25 | Signal concentrated in low-activity users (nprior<4, 36% of val rows, AUC ~0.785) | prof, hist, cc30, popd, lc, pmi masked to nprior<4 | all <= -0.000002. Dead |

## Conclusions
- The base is saturated against every cheap signal family I could think of from the raw data: event-level click propensity, user heterogeneity, item popularity shape, item drift at hour and day scale, slate composition (co-impression PMI, impression embeddings), exact item transitions, user-cluster CTR, time-bucket taste, impression recency. Nothing clears 4e-5 at d4, and the three small d4 positives (lc2, popd, pmi) all turn negative at d6.
- The data has no exploitable item-side non-stationarity: item CTR day-to-day changes are uncorrelated (-0.006), hourly bursts carry nothing, and the global event CTR is flat.
- The AUC decay with hours since cutoff is mostly composition. Late first events come from low-activity users, and inside a prior-activity bin the AUC is flat (H24). So user-taste drift is not the lever. The weak segment is low-activity users (nprior<4, AUC ~0.785, 36% of val at d4; eval users have more prior events, median 8 vs 5), and no cheap feature helps there (H25).
- Reusable: fe3/common.py rows(VD) and fe3/g.py (rider gate at VD 4 or 6, d6 base data/r8/d6/box5_d6_base_va.npy) reproduce r8_gate numbers exactly at d4. fe3/small.py, fe3/lastshow.py, fe3/utb.py take VD=6.

## HANDOFF
No pass. No column cleared the gate at both cutoffs, so there is no val/eval file to hand off.
