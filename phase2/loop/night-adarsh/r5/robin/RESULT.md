# Robin r5: replay credit for off-slate switched picks (Strange area 3a)
All diffs are paired against p_r3 (#151) on round-2 labels. SE = user bootstrap (300); h0/h1 = user halves. Scripts: cand.py, q_ins.py, eval.py, pair.py (logs *.out / q_ins.log); tables offslate_counts.csv, corrected.csv; data C:/ta/scratch/robin/.
m 0.05 / 0.15 and ratio a0 b6 are rebuilt with the #151 `_r3_rules` logic on warm rows; m 0.10 reproduces p_r3 on 100 % of rows.

## 1. Switched rows (vs p_r3) whose new pick was not on the realised slate
| candidate | switched | new pick off-slate (of them clicked) | by segment (off-slate) |
|---|---|---|---|
| warm_early_h 36 | 1,938 | 190 (82) | clear fav 170, tie 20 |
| alt_hits | 936 | 0 | (both hits are always on the slate) |
| e36 + alt_hits | 2,874 | 190 (82) | as e36 |
| m 0.05 | 3,650 | 24 (8) | clear fav 22, tie 2 |
| m 0.15 | 2,912 | 334 (135) | clear fav 290, tie 44 |
| ratio a0 b6 | 5,384 | 458 (207) | clear fav 408, tie 50 |
The base p_r3 is off-slate on 153 rows too; it gets the same correction, so every difference below is corrected on both sides.

## 2. Corrections for off-slate picks (811 distinct event-item pairs)
- q_keep (MAIN): the q model is retrained exactly (reproduces wq2 q, max diff 0). The pick is added to the realised slate, its item and slate-aggregate features are recomputed, and it is scored with the user's out-of-fold model, then renormalised. Our submitted item stays on the slate.
- q_swap (UPPER): as q_keep, but our submitted item leaves the slate (we were its only offerer). Applied only on off-slate rows.
- q_simple: the item's click share on clicked round-2 slates of size n+1, shrunk to the size mean with a prior of 10 (median support is only 6 slates). It ignores the user.
- raw = the current replay (off-slate pick scores 0) = lower bound.
- Mean credit for an inserted pick: q_keep 0.42, q_swap 0.56, simple 0.30. On clicked rows the realised score uses the same q as the expected credit.

| vs p_r3 | official raw | q_keep | q_simple | q_swap | realised raw / q_keep | q_keep halves |
|---|---|---|---|---|---|---|
| e36 | +0.14 (0.05) | **+0.25 (0.04)** | +0.21 | +0.28 | +0.47 / +0.56 (0.09) | +0.23 / +0.26 |
| alt_hits | +0.15 (0.05) | +0.15 (0.05) | +0.15 | +0.15 | +0.15 / +0.15 (0.05) | +0.13 / +0.17 |
| e36 + alt | +0.29 (0.07) | **+0.39 (0.07)** | +0.36 | +0.42 | +0.62 / +0.71 (0.10) | +0.36 / +0.43 |
| m 0.05 | -0.69 (0.10) | -0.73 (0.10) | -0.71 | -0.74 | -1.09 / -1.12 (0.18) | -0.50 / -0.98 |
| m 0.15 | +0.06 (0.11) | +0.27 (0.10) | +0.20 | +0.31 | +0.44 / +0.59 (0.19) | +0.23 / +0.30 |
| ratio a0 b6 | +0.13 (0.13) | +0.38 (0.12) | +0.30 | +0.46 | +0.47 / +0.70 (0.24) | +0.29 / +0.47 |

## 3. Does any ranking flip?
- e36 is above +0.14 on every correction: by +0.11 with q_keep (+0.07 simple, +0.14 swap). Its official gain is +0.25 (0.04), 5.6 SE, and both halves are positive.
- e36 now beats alt_hits on the official scale too: +0.10 (0.07) under q_keep, against -0.01 raw. On realised it was already ahead, +0.41 (0.11).
- m 0.15 and ratio a0 b6 gain the most, because they switch the most rows onto off-slate picks. Both move from noise to about 2.5-3 SE. They pass e36 in the point estimate, but neither paired difference is significant:
  - ratio vs e36: +0.13 (0.10)
  - m 0.15 vs e36: +0.02 (0.08)
  - ratio vs e36 + alt: -0.02 (0.11)
- m 0.05 stays clearly negative.
- Caveat: about 2/3 of the gain for ratio and m 0.15 now rests on q for items that no team offered. That is an out-of-distribution use of the model, and no label can check it. Treat it as a bet, not a pass.
- Verdict: no decision flips. e36 + alt_hits stays first and its forecast rises by +0.1. ratio and m 0.15 should not be dismissed on the raw replay; they are worth a combined e36 + alt + ratio run if anyone wants it.
