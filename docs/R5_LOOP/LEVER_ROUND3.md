# LEVER round 3: running list (4 Nov, started 17:40 UTC, hand-in 20:30 UTC)

**Target shape:** gains larger on d6 than on day-4 val, concentrated in heavy users (21+ prior events: val 7 %,
eval 17 %, d6 20 %), as L22 and H33 show.

**Harness (same as round 2):** val leg over P5 (`data/r8/box2_PROBE_P5_va.npy`, pool `va_rowidx` order, cut C4);
**vaW** = the same val leg with rows weighted by eval-share / val-share of their #events-before-cut bucket
(round 2 `act.py`); d6 leg over `data/r8/d6/lev2_d6base_v3.npy` (`box5_d6_rows` order, cut C6). Rider
`probit(rank(base)) + w z(col)`, w by grid on 3 event folds, scored on the 4th, 4 folds x seeds {7, 11}.
Numbers are AUC deltas in 1e-5 with positive folds out of 8. Scripts in scratchpad `lev3/` (copied to
`scripts_r8/lev3/` at hand-in). NMF groups = L22's seed-0 G20 groups (`lev2_nmfg_{mode}_s0_g20.npy`).

## Tests

| # | Hypothesis | Column(s) | val | vaW | d6 | Verdict |
|---|---|---|---|---|---|---|
| 1 | Long-history taste drift and satiation (`f1.py`): recent vs all-time impression group share (`drift_imp`), long-term click group share incl. warm-up history (`clk_long`), recent vs all-time click share (`drift_clk`, `drift_clk2` = last 2 d vs older), 6 h-decayed ignored impressions of the group (`sat_grp`), personal user x group lift shrunk to segment x group (`ug_lift_d`), L22 on last-2-day labels (`l22_rec`, `l22_trend`) | `f1_{va,d6}.npz` | drift_imp -0.84 (5/8); clk_long +0.13 (5/8), rank-normal +0.70 (5/8); drift_clk -0.47 (0/8); drift_clk2 -0.16 (1/8); sat_grp +0.38 (6/8) | -0.60; -0.25; -0.27; -0.34; +1.34 (5/8) | -0.87 (1/8); clk_long +4.14 (5/8); -1.00; -0.94; sat_grp +2.44 (6/8) | DEAD. Drift columns are anti-signal or nothing; long-term click taste is already in the members. (ug_lift_d / l22_rec / l22_trend gated after this row; see test 8) |
| 2 | User propensity drift and staleness, group trends, L22 x activity (`f2.py`) | `u_rdrift` (1-day-decayed any-click logit minus all-time), `u_n24share`, `u_gap`, `g_ctrtrend`, `g_imptrend`, `L22_x_lact` (z(L22) x log1p(#events)/2.5), `L22_heavy13`, `L22_light` | u_rdrift -0.62 (2/8); n24 +0.13; gap -0.66 (0/8); g_ctrtrend +0.39 (5/8, w<0); **L22_x_lact +3.11 (5/8)**; heavy13 +0.93 (6/8); light +1.52 (5/8) | -0.60; +0.46; -0.66; +1.04; L22_x_lact +1.52 (6/8) | u_rdrift +5.75 (7/8); -0.39; +0.43; g_ctrtrend +2.42 (6/8, w>0); **L22_x_lact +18.18 (8/8)**; heavy13 +12.25 (8/8); light +4.32 | DEAD as riders. u_rdrift is d6-only (same story as round 2's u_anyrate: d6 wants less user-propensity). Scaling L22 up for heavy users raises d6 (+18 vs +14.6) but lowers val, so it is not a cleaner L22 |
| 3 | **L22 with segments from RECENT exposure**: k-means (20) on 1-day-decayed impression group mix (+ target slates, L22 convention) | `f3_h1_k20_*` (`f3.py`) | **+5.39 (8/8)**; hl 0.33 d +3.62 (6/8); k-means seeds 1-3: +3.40 (7/8), +5.32 (7/8), +5.90 (8/8) | +4.87 (7/8); seeds +2.84, +5.05, +5.66 | **+14.09 (8/8)**; hl 0.33 +9.62 (8/8); seeds +11.0 (7/8), +9.3 (8/8), +12.4 (8/8) | strong and seed-stable, but with decay the target-period slates of OTHER events dominate the user vector, which breaks the strict leak rule (later slates react to earlier target-period clicks). Superseded by test 5 |
| 4 | Personal repeat / re-show lifts: does this user re-click history items (or click re-shown items) more than the global lift (5.2x / 0.87x)? col = flag x user lift (`f4.py`) | `rep_ulift`, `reshow_ulift` | -0.42 (1/8); -0.15 (4/8) | -0.67; +0.12 | -0.68 (1/8); +0.31 | DEAD |
| 5 | **Strict recent-exposure segments (SRS)**: centroids = k-means(20) on users' 1-day-decayed PRE-CUT impression group mix; each target event is assigned to the nearest centroid from (user's decayed pre-cut counts + its OWN slate's group counts x OW); segment x group lift with labels < cut (K 300, L22 shrinkage). No other target-period slates. | `f5_h1_k20_s0_o{0.1,1}` (`f5.py`) | o0.1 +4.64 (7/8); **o1 +5.88 (7/8)** w +0.022 | +4.54 (6/8); **+5.69 (6/8)** | +9.84 (8/8); **+13.20 (8/8)** w +0.031 | PASSES. Own slate weighted like one day of exposure is best. By activity (seed 0): d6 21+ +23.5 (4/4), [13,21) +4.9, [2,5) +25.2 |
| 6 | SRS given L22 (base + 0.0166 z(L22) val / 0.031 d6) | SRS seed 0 | +0.40 (5/8) | -0.02 (4/8) | +0.27 (5/8) | SRS and L22 carry the same signal (corr 0.83 val / 0.79 d6 / 0.79 eval). SRS is a replacement, not an addition |
| 7 | **SRS bag of k-means seeds 0-4** (mean of per-seed z; pairwise corr 0.85) and L22 given the bag | `lev3_SRS5_{va,d6,ev}` | **+5.66 (7/8)** w +0.0219; L22 given SRS5 **-0.59 (0/8)** | **+5.51 (6/8)**; L22 given -0.92 (0/8) | **+13.41 (8/8)** w +0.0308; L22 given +0.56 (5/8) | **PASSES; HANDOFF H1.** It subsumes L22 on both legs and beats it on val (+5.66 vs +3.06) while obeying the strict own-slate rule. By activity (w 0.022): val [0,2) +7.6, [2,5) +2.7, [5,8) +9.3, [8,13) +2.1, [13,21) +20.7, 21+ -5.1 (1/4, 7 % of rows); d6 +1.9, +25.4, +5.0, +6.1, +8.6, **21+ +28.6 (4/4)** |
| 8 | SRS construction variants (seed 0): half-life 0.5 / 2 d, 40 segments, own-slate weight 2 / 0.5; plus test 1's `ug_lift_d`, `l22_rec`, `l22_trend` and test 2's `g_imptrend` | `f5_*`, `f1`, `f2` | hl0.5 +5.65 (7/8); hl2 +3.75 (6/8); k40 +5.62 (7/8); o2 +4.57 (6/8); o0.5 +5.44 (7/8); ug_lift_d -0.47 (2/8); l22_rec +3.17 (6/8); l22_trend +0.44 (4/8, w<0); g_imptrend +0.63 (6/8) | +4.43; +2.49; +4.67; +4.74; +4.89; -0.07; +2.78; +0.28; +0.77 (7/8) | +7.68 (8/8); +14.33; +12.80 (7/8); +12.48 (7/8); +11.43 (8/8); -0.24; +13.57 (8/8); **+8.00 (8/8, w<0)**; +0.40 | SRS is flat around hl 1 d / 20 segments / own-slate weight 1, so the HANDOFF settings are not a lucky corner. l22_trend: d6 wants the recent-label lift pulled BACK toward the full-window lift (older labels generalise better at C6), val does not care |

## HANDOFF

### H1. SRS5: strict recent-exposure segment x group lift (an L22 replacement, not an addition)
- **What:** L22's lift with better, stricter segments. 20 k-means centroids are fit on each user's 1-day-half-life
  decayed PRE-CUT impression group mix (L22's seed-0 NMF G20 groups). Each target EVENT is assigned to its nearest
  centroid from (the user's decayed pre-cut counts + its own slate's group counts). The lift is segment x group,
  labels < cut, K 300 (L22 shrinkage). Unlike L22, no other target-period slates feed the user vector (L22 uses all
  of the user's target slates). Bag = mean of per-seed z over k-means seeds 0-4.
- **Files:** val `data/r8/d6/lev3/lev3_SRS5_va.npy` (pool `va_rowidx` order, md5 1e016383); eval
  `data/r8/d6/lev3/lev3_SRS5_ev.npy` (pool `ev_rowid` order, labels < 1737936000, md5 40f38115); d6
  `data/r8/d6/lev3/lev3_SRS5_d6.npy` (`box5_d6_rows` order, md5 8f37a558). All have mean 0 and sd 0.94.
- **Numbers:** val over P5 **+0.0000566, 7/8**, w +0.0219; eval-mix reweighted val **+0.0000551, 6/8**; d6 over v3
  **+0.0001341, 8/8**, w +0.0308. L22 given SRS5: val -0.59e-5 (0/8), d6 +0.56e-5 (5/8). SRS5 given L22: ~0.
- **Build:** `score = probit(rank(base)) + 0.022 * col / 0.94` (z on each side). **Use INSTEAD of L22**, not with it.
- **Scripts:** `scripts_r8/lev3/f5.py` (`python f5.py {va|d6|ev} 1 20 SEED 1`, writes `f5_h1_k20_s{SEED}_o1_{mode}.npy`),
  bag is the mean of z over seeds 0-4; gate `scripts_r8/lev3/g2.py`, conditional gate `g2c.py`.
- **Risks:** (1) same signal family as L22, which sat in the riders file that lost on public; the heavy-user shape
  (d6 21+: +28.6, 4/4) is the reason to trust it. (2) the NMF groups still come from L22's fit (impressions < cut +
  target slates, label-free); a strict pre-cut-only NMF version is test 9.
