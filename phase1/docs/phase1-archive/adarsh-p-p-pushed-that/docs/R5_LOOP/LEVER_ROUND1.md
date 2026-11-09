# LEVER round 1: running list (4 Nov, started ~04:10 UTC)

Gate (R8 rule 5): `probit(rank(base)) + w*z(col)`, w by grid search (+-0.0025..0.25, refined) on the 3 training folds,
scored on the held-out fold, 4 random event folds x 2 fold seeds = 8 deltas. Two bases:
- **b** = B176 (`box3_B176_va.npy`, val 0.81954).
- **b2** = B176 + L1 (+0.0245) + L22 seg20 (+0.0125) + agevi (-0.0165), the sweep's weights (val 0.81970). b2 is the
  base that matters, because the builder is adding those three.

Harness: scratchpad `lev/lc.py` (gate), `lev/scr.py` (parallel screen), `lev/sh.py` (split-half residual screen),
column scripts `lev/f*.py`, log `lev/gates.log`. Check: L1 over b gives +6.6e-5 (6/8) with these fold seeds (sweep: +7.8, 7/8).
On b2, adding L1 again reads -1.2e-5 (0/8). **A column that carries nothing reads about -0.3 to -1.5e-5 on this gate**
(w fitted on noise), and the fold sd for a real +5e-5 rider is about 7e-5, so 7/8 needs a true effect of roughly +3e-5.

## Tests

| # | Hypothesis | Column(s) | over b (e-5, folds) | over b2 | Verdict |
|---|---|---|---|---|---|
| 1 | Warm-up clicks (581k before 20 Jan, 2x the pre-cutoff train clicks) give a sharper group x tb lift than L1's train labels | `wL1_all`: log P(g20 \| tb) / P(g20) over all unique history clicks before the cutoff, shrunk | +4.7 (7/8) | -1.5 (0/8), w 0 | DEAD as a rider: same signal as L1, noisier. The warm-up-only table (`preT0`) has corr 0.75 with L1's table, so the mechanism replicates on independent data |
| 2 | Group x finer time / day type from warm-ups (warm-ups cover two weekends; pre-cutoff train has none) | `wL1_hour`, `wL1_dt`, `wL1_tbdt`, `wL1_tbdt - wL1_all` | +2.3, +0.9, +5.2, -0.1 | -1.7 (2/8) for tbdt; dt-part -0.3 (6/8) | DEAD: group x day type is noise, hour adds nothing beyond tb |
| 3 | Item-level tb profile from warm-ups (3x the data Fable's 14h had) | `wI_tb_k20/k60`, deviations from the group lift | -0.9..-1.4 | -0.5..-1.2 | DEAD (as 14h) |
| 4 | Item evidence offsets (impressions, clicks, warm clicks, shrunk CTR, warm clicks per impression) | 6 columns | -1.6..+0.3 | -1.5..+0.3 | DEAD: B176 is calibrated on item evidence |
| 5 | Slate composition (number of groups in slate, slate mean / candidate-minus-slate of pop, warm, CTR, L1) | 9 columns | all <= 0 except s_dev_L1 (= L1) | s_mean_L1 +0.8 (5/8, w < 0); rest <= 0 | DEAD (slate mean L1 with negative weight = MNL competition, too small) |
| 6 | Split-half residual structure over b2 (30 keys; main effects backfit within each half) | g20 x {tb, dt, hour, delay day, last-click group, same-as-last, history length, gap, seg8, home tb}; taste-cluster x {tb, dt, g20, pop}; item x {dt, seg8}; event keys seg8/home tb/histlen/gap x tb | best: g20 x same-group-as-last-click +0.20 (se 0.16), EV gap x tb +0.31 (se 0.21), g20 x history length +0.11 (se 0.09) | - | nothing beyond noise; g20 x tb itself is -0.08 on b2 (L1 has taken it) |
| 7 | Certainty / temperature: within-event spread scaled by user or item evidence; base shape (square, event mean, max, gap to max, rank, softmax) | 14 columns from b2 itself | - | all -0.7..+0.15 | DEAD: b2 is calibrated in shape and certainty |
| 8 | Fable's 14 raw columns one at a time (and log versions), with this additive gate rather than a GBDT residual | delay, gaps, counts, history length, repeats, ... | - | all -1.4..-0.3 | DEAD |
| 9 | A second item partition x tb on top of L1 (K10, NMF10, NMF20 2nd group, SVD-15 k-means 20/40 x 2 seeds, taste clusters 20/50, taste x g20) | 11 lift columns | - | all -1.3..-0.2 | DEAD: L1 takes the whole group x tb mechanism; no partition bag helps |
| 10 | Scale-aware riders (an additive logit offset has a level-dependent slope in probit-rank space) | L1/L22/agevi x slope, x b2, x event mean, x deviation | - | best L1 x deviation +0.5 (6/8), L22 x deviation +0.3 (6/8) | DEAD (sub-noise) |

**Base change (04:00 UTC):** b2 is now the builder's team base `data/r8_b176_riders_va.npy` = B176 + L1 (0.025) + L22
(0.0165), val 0.819664 (corr 0.99986 with my earlier b2, so tests 1-10 stand). agevi is out of the team base.

| # | Hypothesis | Column(s) | over b2 (e-5, folds) | Verdict |
|---|---|---|---|---|
| 11 | Catch-all: regularised residual LightGBM (8 leaves, min leaf 3000, init = isotonic(b2) logit on train folds), OOF on 4 event folds, 25 features (contexts, g20 categorical, user / item counts, repeats, slate, L1, L22, base level) | OOF residual at 25-400 rounds | best r200 +0.8 (5/8), r100 +0.7 (6/8) | DEAD: no non-linear structure left on these axes. Note for L1c (L1 inside a LightGBM head): this residual GBDT had g20, tb and L1 and found < +1e-5, so expect little from L1c |
| 12 | User taste certainty: history resultant length R, R minus 1/sqrt(n), history group entropy; as event offsets and x within-event deviation | 9 columns | best u_Hent +0.6..+0.7 (5-6/8, w > 0); rest <= 0 | DEAD (sub-noise) |
| 13 | Audience-adjusted item CTR (clicks / expected clicks given the users it was shown to), choice share in clicked events | 3 columns | -0.3..-0.2 | DEAD |
| 14 | MNL competition term for L1: `-P(any) * slate mean z(L1)` (an additive utility shift should be partly cancelled at event level) | L1_mnlcorr | +0.6..+0.7 (6/8), fitted ratio to L1 weight ~ -0.4 as MNL predicts | real sign, too small to keep |
| 15 | Group / pop x user context lifts from pre-cutoff rows (interaction only, shrunk): g20 x history length, pop decile x history length, g20 x same-group-as-last-click, g20 x last-click group (20x21), taste cluster x last cluster, pop x tb | 6 columns | g_x_hl +1.2 (6/8), pop_x_hl +1.7 (5/8), both **negative weight**; rest <= +0.1 | sub-bar. Negative weight on a pre-cutoff lift = the base over-applies an item x user-evidence interaction (same family as gA2_T3, which reads +0.95 7/8 on b2, w -0.0095; corr with my columns 0.00) |
| 16 | Warm-up item birth (first warm click or impression) as item age, and age x evidence | 2 columns | -1.4, -0.6 | DEAD |
| 17 | Three-way split-half residual checks on b2: g20 x tb x {seg4, seg8, history length, day type, pop}; g x hl; pop x hl; g x pop; seg8 x hl | 10 keys | all within 1 se (pop4 x hl4 +0.32, se 0.25, 16 cells) | DEAD: no group-level context structure left |
| 18 | Item-level residual left in b2 | split-half by item (items with >= 10 / 20 / 40 val rows) | +0.008 (12,878 items, se 0.009) / +0.010 / +0.065 (350 items, se 0.053) | items are clean |
| 19 | Raw Rocchio-taste cosines with other item-vector sets (prod, Fable's posterior-mean f3pm1, lw, K14/K20/K28, warm) and differences vs prod | 16 columns | all <= -0.4 except dcos_pm +0.85 (6/8) | the posterior-mean items carry a little signal as a rider; the F3PM24 box job is the right test |
