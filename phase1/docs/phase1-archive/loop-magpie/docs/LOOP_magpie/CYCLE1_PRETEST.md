# CYCLE 1 pre-tests (magpie-pretester, 3 Nov 2026): picks 1 and 2 both DEAD

Script `tools/loop/mg_c1_pretest.py` (67 s wall on the laptop, < 3 GB). Log `work_c1/pretest.log`.
Helpers: `tools/loop/mg_c1_trainrowid.py` (val-row rowids from train.csv, aligned on the clicked column for all 6.87 M rows
and on the event hash), `tools/loop/mg_c1_rgdecode.py` (reads the rg npz's object `rowid` array by walking pickle
opcodes with `pickletools.genops`, never unpickling).

## Setup
- Rows: r6_rg pool val rows (479,090 rows, 47,909 day-4 first events, 30,145 clicked). Folds: hash(ev) % 4 (gate folds).
- Base: `combo6_va.npy` (box2_a2_combos_va.zip), rank-scaled; per-fold logistic calibration on [probit rank, square, gap
  to event max, log event sum] = init_score. Residual: LightGBM lr 0.01, 7 leaves, min_data 2000, L2 10, ff/bf 0.8,
  250/500 rounds (box3 resmine/j29 shallow arm).
- Exposure columns at C4 via `r5b_expo.exposure_feats` exactly as `box/box4_mixexpo.py` (train impressions < C4 + own
  slate): ex_cos (+dmax, rk), ex1_17 (+dmax, rk), ex_unorm, ex_nimp; ui_imp = pre-C4 user x item impressions.
- A2 parts (`agent-exchange/2026-11-02_nihal-to-box_a2-parts.zip`, main): `j14cen_va` (J), `a1terms_va` (R; one
  column, not R1/R2). va_rowidx equal to the pool's and to combo6's. Alignment check: J standalone AUC 0.79177
  (= the documented value); Spearman(J, combo6) 0.899.
- rg columns: `box1_rgcols_val_c4.npz` (16 cols), joined by rowid; coverage 0.99985, rest mean-filled. Best single
  col AUC 0.79708.
- Arms: A = expo control; B = A + J, R, J_rk, J_dmax; C = B + J*ex_cos, J*ex1_17, J*log1p(ui_imp); RG = A + 16 rg cols.
  (Optional G6 arms skipped: no laptop G6 columns; not needed given the results.)

## Results (global OOF AUC; combo6 raw 0.81880, calibrated 0.81885; within-slate on clicked events, combo6 0.80640)

| delta | R250 global | R250 folds | R500 global | R500 folds | within R250 / R500 |
|---|---|---|---|---|---|
| A - cal (control) | +0.00001 | +7 +7 -10 +1 (3/4) | -0.00002 | +4 +8 -16 -3 (2/4) | +0.00029 / +0.00019 |
| **B - A** (A2 block) | +0.00002 | +2 -3 +7 +4 (3/4) | +0.00003 | +5 -3 +8 +8 (3/4) | -0.00020 / +0.00007 |
| **C - A** (A2 + x expo) | +0.00002 | 0 -4 +9 +6 (3/4) | +0.00004 | +6 -7 +11 +10 (3/4) | -0.00007 / +0.00020 |
| C - B (products only) | +0.00000 | (2/4) | +0.00000 | (3/4) | +0.00013 / +0.00013 |
| **RG - A** (rg block) | -0.00000 | -5 -1 +1 +9 (2/4) | -0.00000 | -3 -6 -2 +15 (1/4) | -0.00010 / +0.00008 |
| B - combo6 raw | +0.00008 | (4/4) | +0.00007 | (4/4) | |
| C - combo6 raw | +0.00009 | (4/4) | +0.00007 | (4/4) | |
| RG - combo6 raw | +0.00006 | (4/4) | +0.00003 | (3/4) | |

(fold deltas in units of 1e-5). The "vs combo6 raw" rows include +0.00005 of pure calibration/reshaping (cal - raw, no
columns) and +0.00001 of exposure control; they are not block gains. The block gain is the row vs A.

Gain shares in B: R 0.15, J 0.09, J_dmax 0.09 (the GBDT uses the columns, but the splits only reshuffle what combo6 carries).

## Verdicts
- **Pick 1 (A2 joint-MAP taste block): DEAD.** B - A +0.00002/+0.00003 (3/4), C - A +0.00002/+0.00004 (3/4), far under
  +0.00010 (4/4). The taste x exposure products add +0.00000 (matches L25). combo6 already carries J's information
  (its a2-form linear term plus the L14/G6 heads). Do not build J30 (per-cutoff A2 fits + mg_head adapter); Pick 4 falls
  with it.
- **Pick 2 (Russ-YANG 16 rg cols): DEAD,** as CYCLE1 expected. RG - A -0.00000 (2/4 at R250, 1/4 at R500). Reading per
  CYCLE1: J26c not worth a box; J25/J27 expected +0.0000..+0.00005; let running ones finish, queue nothing more on this block.

No PASS, so no build-job spec.

Leak status: J/R are Nihal's pre-C4 val scores (pool order verified); rg cols fitted < C4 (box1); exposure columns use
label-free pre-C4 impressions + own slate (production rule). The calibration uses only training-fold labels.
