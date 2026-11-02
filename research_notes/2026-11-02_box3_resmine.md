# box3 batch 1 (2 Nov 2026, 14:20-14:40 UTC): residual mining over the kept blend: NEGATIVE

**Question.** Is there any cheap raw signal (item, user, user x item counts, slate composition, timing) that the kept
blend (pool + kept.json, val 0.81802) does not already carry? This is a broad screen for "simple structure we missed"
before spending hours on mechanisms.

**Design** (`box/box3_resmine.py`, 1 min, 1.7 GB peak RAM, 46 threads). VAL_DAY=4 pool rows (479,090 rows, 47,909 first
events), the gate's 4 event folds. All features use only rows/clicks with time < C4 (1737676800) plus the scored slate.
- Base: kept blend; per training fold a logistic calibration on [probit rank, its square, gap to event max, log event
  sum], used as LightGBM `init_score`; LightGBM learns the residual only (lr 0.01, 31 leaves, min leaf 400, L2 10).
- Arm A: residual on pool-derived columns only (score, within-event rank, gap to max, event mean, event sum).
- Arm B: arm A + 36 raw columns: item impressions / clicks / shrunk CTR / no-click-event share / history clicks (all,
  warm-up only) / distinct clickers / history clicks per impression / audience c_u; user impressions / clicks / events /
  shrunk has-click rate / history clicks; user x item shown-before and clicked-before; delay since C4, time bucket,
  day type, gap since the user's last event, hours since last history click, history length, distinct history items,
  in-history count; for 4 item columns the within-slate rank, gap to slate max and slate mean; repeat and
  seen-before counts in the slate.

**Result** (global AUC, out-of-fold):

| | 150 rounds | 400 rounds |
|---|---|---|
| base (kept blend) | 0.81802 | 0.81802 |
| calibrated base (init only) | 0.81800 | 0.81800 |
| arm A (re-shape only) | 0.81778 (-0.00025) | 0.81745 (-0.00058) |
| arm B (+ raw) | 0.81791 (-0.00011) | 0.81777 (-0.00026) |

A first version that trained the GBDT from scratch on the features (no init_score) lost 0.0024 even with the pool score
as a feature, so the residual design is required. No arm beats the base at any round count, and B's edge over A is B
over-fitting less. Fold noise is about +-0.0001, so any single missing raw feature worth >= +0.0003 would have shown.

**Reading.** The kept blend already carries everything in item / user / pair counts, slate composition and timing.
This agrees with Q23 (group-level exposure columns +0.00015 at most), Q8 (recency), Q14 (sequences), box4 batch 1
(drift, context, delay) and Fable rounds 3-4 (estimation-limited). A bomb, if there is one, is not a missing column of
this kind. It would have to be a better *estimator* (more information per click) or an input we don't build at all.

**Not a candidate; no job written.**
