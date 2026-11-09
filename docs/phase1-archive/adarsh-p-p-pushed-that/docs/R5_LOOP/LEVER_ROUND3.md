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
| 9 | Event-level views of SRS5: within-event centred (`cen`), event mean (`emean`), event max (`emax`) (`evc.py`) | `evc_{va,d6}.npz` | **cen +5.77 (7/8)**; emean -0.25 (4/8); emax -0.17 (3/8) | **cen +5.49 (7/8)**; -0.79; -0.17 | **cen +14.39 (8/8)**; -0.27; -0.96 | The event-level part of SRS is noise: centring it within the slate keeps the whole gain and makes vaW 7/8. **SRS5c = HANDOFF H1** |
| 10 | Fold-seed robustness: 16 new folds (fold seeds 13, 17, 19, 23), positives out of 16 | SRS5c, SRS5, L22 | SRS5c +5.79 (14/16); SRS5 +5.66 (15/16); L22 +3.32 (14/16) | +5.61 (15/16); +5.42 (14/16); +3.08 (12/16) | +14.07 (14/16); +12.61 (14/16); +12.79 (14/16) | SRS5c holds on fresh folds; it is +2.5e-5 over L22 on val and +1.3e-5 on d6 |
| 11 | Soft segment assignment (softmax over centroid distances, tau 0.3 / 1 x median gap) instead of hard k-means, seed 0 (`f7.py`) | `f7t{0.3,1}` | +5.25 (7/8); +5.30 (7/8) | +5.19 (6/8); +5.22 (5/8) | +13.34 (8/8); +12.42 (8/8) | no better than hard seed 0 (+5.88 / +13.20). Bagging seeds already smooths the quantisation |
| 12 | **Fully strict groups**: KL-NMF(20) refit on impressions < cut ONLY (no target slates at all; every target item was already seen before each cut), then SRS bag of 5 + event centring (`f6_nmf.py`, `GF=strict f5.py`); and a 50/50 mix with SRS5c | `lev3_SRSs5c_{va,d6,ev}`; `SRSmix` | **+4.37 (7/8)** w +0.019; mix +5.64 (7/8) | +4.45 (6/8); mix +5.69 (6/8) | **+11.54 (7/8)** w +0.029; mix +14.35 (8/8) | PASSES (val 7/8, d6 7/8). About 1.4e-5 weaker on val than SRS5c, corr 0.80-0.85 with it. **HANDOFF H1b** for anyone who wants zero target-period information outside the row's own slate. The mix adds nothing over SRS5c |
| 13 | Is SRS5c additive with L1 (g20 x tb)? Conditional gates with the other at a fixed weight (L1 0.025, SRS 0.022) | `fable2_g20tb_va` / `box4_L1_d6` | SRS5c given L1 +5.75 (7/8); L1 given SRS5c +7.40 (7/8) | +5.55 (7/8); +4.41 (7/8) | +14.39 (8/8); +4.61 (6/8) | ADDITIVE: L1 + SRS5c stack the way L1 + L22 did |
| 14 | Segment x ITEM columns on SRS segments (seed 0): the item's exposure share within the segment vs expected (`si_expo`, policy targeting), and segment x item CTR lift shrunk (K 50) to the segment x group rate (`si_lift`); `_c` = event-centred (`f8.py`) | `f8_{va,d6}.npz` | si_expo +2.87 (7/8); **si_expo_c +3.39 (7/8)**; si_lift -0.51 (1/8); si_lift_c -0.51 (0/8) | +2.80 (6/8); +2.71 (6/8); -0.52; -0.39 | +6.22 (8/8); **+6.99 (7/8)**; -0.34; -0.38 | si_expo_c passes alone, but see test 15. Item-level CTR is dead again (as test 17 of round 2) |
| 15 | si_expo_c given SRS5c (0.022) | `siexc` | -0.60 (1/8) | -1.03 (0/8) | -0.30 (3/8) | DEAD: subsumed by SRS5c (corr 0.78) |
| 16 | SRS5c given the H33 cap (`fe/evmass_P5_va`, `fe/evmass_lev2v3_d6`, 0.015) | SRS5c | +5.80 (7/8) | +5.59 (7/8) | +14.20 (7/8) | ADDITIVE with H33 |
| 17 | **SRS10c**: SRS bag over k-means seeds 0-9, event-centred (corr 0.993 with SRS5c) | `lev3_SRS10c_{va,d6,ev}` | **+5.99 (7/8)** w +0.0219; 16 fresh folds +5.94 (14/16) | **+5.68 (7/8)**; fresh +5.59 (14/16) | **+15.30 (8/8)** w +0.0322; fresh +14.40 (14/16) | **HANDOFF H1 (replaces SRS5c).** By activity (w 0.022): val [0,2) +9.0, [2,5) +2.9, [5,8) +8.5, [8,13) +3.1, [13,21) +19.5, 21+ -3.5 (1/4); d6 -3.1, +23.6, +12.9, +7.1, +9.1, **21+ +27.9 (4/4)** |
| 18 | SRS with CLICK-based item groups (KL-NMF(20) on clicks < cut incl. visible history; `f6c_nmf.py`, `GF=strictclk`), bag of 3 + centring | `SRSclk3c` | +0.37 (4/8) | -0.12 (4/8) | +1.57 (5/8) | DEAD (corr 0.36-0.41 with SRS10c). The signal lives in EXPOSURE-defined groups and segments (the policy's own taxonomy), as round 2 test 16 also found for segments |
| 19 | NMF-seed robustness: SRS on L22's NMF seeds 1 and 2 (k-means seeds 0-2 each, bag + centring), alone and mixed 50/50 with SRS10c | `SRSn12c`; `lev3_SRSmix3n` | n12c +3.76 (7/8); **mix +5.21 (7/8)** w +0.021 | +2.71 (6/8); **mix +4.50 (7/8)** | n12c +15.74 (8/8); **mix +16.07 (8/8)** w +0.034 | NMF seed 0 is a good draw on val (+6.0 vs +3.8 for seeds 1-2), as for L22, while d6 is +15-16 for every seed. The mix over 3 NMF seeds is the less lucky version: **HANDOFF H1c** |
| 20 | SRS shrinkage K 100 / 300 / 1000 (bag of k-means seeds 0-2, centred) | `SRS3cK*` | +6.18 / +6.20 / +6.14 (all 7/8) | +5.40 / +5.60 / +5.69 (all 7/8) | +14.29 / +14.25 / +14.10 (all 8/8) | flat: K 300 kept |
| 21 | Segment transition: long-term segment (undecayed pre-cut exposure, k-means 20) x recent SRS segment x group lift, as a residual on the SRS rate (K 300), bag of 3 + centring, gated given SRS10c (`f9.py`) | `pair3c` | -0.63 (1/8) | -1.20 (0/8) | -1.39 (2/8) | DEAD: where the user came from adds nothing once the current exposure segment is known |
| 22 | SRS on strict NMF with 40 groups (`f6b_nmf.py`, `GF=strict40`), bag of 3 + centring; alone and given SRS10c | `SRSg40c` | +2.32 (6/8); given -1.32 (0/8) | +2.28; -1.74 | +4.85 (7/8); given -0.83 (4/8) | DEAD: finer groups are noisier (corr 0.70-0.74) |
| 23 | Heavy-user-only versions of tests 1, 2 and 4: rank-normal column x 1[#events < cut >= 13] (`fh_{va,d6}.npz`) | 13 columns `*_h13` | best: **sat_grp_h13 +2.22 (5/8)**; l22_rec_h13 +0.81 (6/8); g_ctrtrend +0.37; rest -1.0..+0.1 | sat_grp_h13 +3.23 (6/8); rest <= +0.6 | sat_grp_h13 +3.43 (7/8); l22_rec_h13 +10.09 (8/8); l22_trend_h13 +7.12 (8/8, w<0); rest -1.0..+1.2 | nothing passes. Restricting drift / propensity / repeat columns to heavy users does not wake them up |
| 24 | sat_grp_h13 given SRS10c | `sath13` | +0.61 (4/8) | +0.47 (5/8) | -0.08 (7/8) | DEAD: heavy-user group satiation is the same exposure signal SRS already carries |
| 25 | Base dependence (risk check): SRS10c and L22 on single-family d6 bases instead of the P5-weighted v3 blend | box5_d6_base_va (0.83544), box5_r18j40dk16s4 (0.83880) | - | - | SRS10c +0.50 (5/8) / -0.08 (5/8); L22 +0.26 (4/8) / +0.54 (5/8) | Same caveat as round 2's L22: the gain fills a gap that P5's member mix (rg members + f24 / W6b offsets) leaves, so it only shows on a P5-like base. v3 is the P5 proxy, so the HANDOFF numbers stand for P5-family bases, not for other bases |
| 26 | Val leg on the shipped-blend bases: B176 + L1 (`data/r8_b176_L1only_va.npy`) and B176 (`data/r8/b176_va.npy`); SRS10c vs L22 vs SRSmix3n | - | B176+L1: **SRS10c +6.23 (7/8)**, L22 +3.29 (7/8), mix +5.66 (7/8); B176: SRS10c +6.03 (7/8), L22 +3.21 (7/8), mix +5.47 (7/8) | B176+L1: **+6.67 (7/8)**, +3.71 (6/8), +5.61 (7/8); B176: +6.74 (7/8), +3.73 (6/8), +5.65 (7/8) | (no B176 d6 base) | On the shipped blend's base, swapping L22 for SRS10c is worth about +3e-5 on val (+3e-5 on eval-mix val too) |
| 27 | Item groups from age x popularity at the cut instead of NMF (`f10_agepop.py`) | - | - | - | - | DEGENERATE, not gated: every target item was first shown more than 48 h (val) / 96 h (d6) before the cut, so "age" is constant and this reduces to round 2's segment x popularity test (dead) |
| 28 | SRS bagged over half-lives 0.5 / 1 / 2 d (k-means seeds 0-2 each, 9 columns), centred | `SRShl3c` | +5.73 (7/8) | +4.73 (7/8) | +15.10 (8/8) | no better than hl 1 alone (3-seed: +6.20 / +5.60 / +14.25) |
| 29 | **SRS with the user's own decayed pre-cut CLICKS added to the segmentation vector** (impression counts + CW x click counts, same 1-day decay; `f11.py`), 3-seed bags, centred | `SRScw{2,5,15}c` | CW 2 **+8.12 (8/8)**; CW 5 +6.70 (7/8); CW 15 +3.82 (7/8) | +6.93 (6/8); +6.29 (6/8); +3.44 (6/8) | +13.62 (8/8); **+16.72 (8/8)**; +13.70 (7/8) | Clicks in the segmentation vector help a little (CW 0 3-seed reference: +6.20 / +5.60 / +14.25), too much click weight hurts. The two legs pick different CW, so I bag CW 0 / 2 / 5 instead of choosing (test 30) |
| 30 | 10-seed bags for CW 2 and CW 5, and **SRScwmix** = z-sum of SRS10c (CW 0), CW 2 and CW 5 bags (pairwise corr 0.85-0.94) | `lev3_SRScw{2,5}c10`, `lev3_SRScwmix` | CW2 +7.17 (8/8); CW5 +7.50 (7/8); **mix +7.45 (7/8)** w +0.0244 | +6.05 (6/8); +6.79 (6/8); **mix +6.80 (7/8)** | +13.66 (7/8); +14.63 (7/8); **mix +15.25 (7/8)** w +0.0322 | **PASSES; HANDOFF H2.** +1.5e-5 over SRS10c on val, d6 equal |
| 31 | SRScwmix robustness: 16 fresh folds; shipped-blend base B176 + L1; by activity (w 0.025) | `lev3_SRScwmix` | fresh **+7.06 (15/16)**; on B176 + L1 **+7.68 (7/8)** | fresh +6.64 (14/16); B176 + L1 +7.88 (7/8) | fresh +15.20 (14/16) | holds. By activity: val [0,2) +12.1, [2,5) +1.7, [5,8) +11.7, [8,13) +6.4, [13,21) +19.4, 21+ -3.7 (1/4); d6 -5.2, +24.7, +12.3, +6.7, +8.2, **21+ +35.2 (4/4)** |

## HANDOFF

### H1. SRS10c: strict recent-exposure segment x group lift, event-centred (an L22 REPLACEMENT, not an addition)
- **What:** L22's lift with better and stricter segments. 20 k-means centroids are fit on each user's 1-day-half-life
  decayed PRE-CUT impression group mix, using L22's seed-0 NMF G20 groups. Each target EVENT is assigned to its nearest
  centroid from (the user's decayed pre-cut counts + its own slate's group counts). The lift is segment x group with
  labels < cut and K 300 (L22's shrinkage). Bag = mean of per-seed z over k-means seeds 0-9, then centred within each
  event (the event mean is noise: test 9). Unlike L22, no other target-period slates enter the user vector.
- **Files:** val `data/r8/d6/lev3/lev3_SRS10c_va.npy` (pool `va_rowidx` order, md5 0c3f0694); eval
  `data/r8/d6/lev3/lev3_SRS10c_ev.npy` (pool `ev_rowid` order, labels < 1737936000, md5 fe2ad49f); d6
  `data/r8/d6/lev3/lev3_SRS10c_d6.npy` (`box5_d6_rows` order, md5 beeb287a). The sd is 0.88-0.89 on all three.
  The 5-seed version `lev3_SRS5c_*` (md5 ec915eae / 6f531c0f / 04749e8d) is the same column (corr 0.993).
- **Numbers:** val over P5 **+0.0000599, 7/8**, w +0.0219; eval-mix reweighted val **+0.0000568, 7/8**; d6 over v3
  **+0.0001530, 8/8**, w +0.0322. On 16 fresh folds: val 14/16, vaW 14/16, d6 14/16. L22 given SRS: val 0/8 (w 0).
  Additive with L1 (test 13: L1 given SRS +7.40 7/8 val) and with the H33 cap (test 16). On B176 + L1 (the shipped
  blend without L22) it reads val +6.23 7/8, vaW +6.67 7/8, against L22's +3.29 / +3.71 (test 26).
- **Build:** `score = probit(rank(base)) + 0.022 * col / sd(col)`. **Use INSTEAD of L22.** If the base already holds
  L22, swap it out; do not stack the two.
- **Scripts:** `scripts_r8/lev3/f5.py` (`python f5.py {va|d6|ev} 1 20 SEED 1`, seeds 0-9), then
  `scripts_r8/lev3/bagc.py <dir>/f5_h1_k20 10 lev3_SRS10c` (z, mean, event-centring). Gates:
  `scripts_r8/lev3/g2.py` and `g2c.py`.
- **Risks:** (1) It is the same family as L22, which sat in the riders file that lost on public. The heavy-user
  shape is the reason to trust it: d6 21+ +27.9 (4/4), and 21+ users are 17 % of eval rows against 7 % of val rows.
  Val 21+ is slightly negative (-3.5, 1/4), on 7 % of rows. (2) Its NMF groups come from L22's fit, which used
  impressions < cut + all target slates (label-free). H1b removes that. (3) Base dependence (test 25): on
  single-family d6 bases it is ~0, like L22. Use it only on a P5-family base.

### H1b. SRSs5c: same, with NMF groups refit on pre-cut impressions only (fully strict)
- Files: `data/r8/d6/lev3/lev3_SRSs5c_{va,d6,ev}.npy` (md5 88b1cf74 / b804d801 / d3480228; same orders as H1).
  Built with `f6_nmf.py` and then `GF=strict f5.py`.
- val **+0.0000437, 7/8** (w +0.019); vaW +0.0000445, 6/8; d6 **+0.0001154, 7/8** (w +0.029).

### H1c. SRSmix3n: SRS10c + the same construction on L22's NMF seeds 1 and 2 (z-sum), the less lucky version
- Files: `data/r8/d6/lev3/lev3_SRSmix3n_{va,d6,ev}.npy` (md5 1b6aac2b / 151d70f2 / eea34204; same orders as H1;
  sd 1.94-1.98, so use z on each side). val **+0.0000521, 7/8** (w +0.021); vaW +0.0000450, 7/8; d6 **+0.0001607,
  8/8** (w +0.034). The eval NMF groups for seeds 1 and 2 are the round-2 caches `lev2_nmfg_ev_s{1,2}_g20.npy`.
- Pick H1 if you trust the val read, H1c if you would rather not bet on NMF seed 0. Both replace L22.

### H2. SRScwmix: SRS with the user's own recent clicks in the segmentation vector (stronger, a little more tuned)
- **What:** H1's construction, plus the user's decayed pre-cut labelled clicks (same 1-day half-life) added to the
  segmentation vector at weight CW: `Uc = decayed impression group counts + CW * decayed click group counts`.
  Labels and impressions < cut plus the row's own slate, as in H1. 10-seed bags at CW 0 (= SRS10c), 2 and 5, each
  event-centred, then z-summed. I bagged over CW because the two legs prefer different CW (test 29).
- **Files:** val `data/r8/d6/lev3/lev3_SRScwmix_va.npy` (pool `va_rowidx` order, md5 70294023); eval
  `data/r8/d6/lev3/lev3_SRScwmix_ev.npy` (pool `ev_rowid` order, md5 1d9c3933); d6
  `data/r8/d6/lev3/lev3_SRScwmix_d6.npy` (`box5_d6_rows` order, md5 e89d24a6). sd 2.90-2.91, so use z on each side.
- **Numbers:** val over P5 **+0.0000745, 7/8** (w +0.0244); vaW **+0.0000680, 7/8**; d6 **+0.0001525, 7/8**
  (w +0.0322). 16 fresh folds: val 15/16, vaW 14/16, d6 14/16. On B176 + L1: val +7.68e-5 7/8, vaW +7.88e-5 7/8.
- **Build:** `score = probit(rank(base)) + 0.024 * z(col)`. It replaces L22, and it replaces H1 (H1 is one third of it).
- **Scripts:** `scripts_r8/lev3/f11.py` (`CW=2 python f11.py {va|d6|ev} 1 20 SEED 1`, seeds 0-9; CW 5 likewise), then
  `bagc.py <dir>/f5cw2_h1_k20 10 lev3_SRScw2c10` (and cw5), then the z-sum with `lev3_SRS10c`.
- **Choice:** H2 is the stronger read on both val legs and on fresh folds. H1 is the more conservative one, with one
  fewer tuned knob. The risks are the same as H1's, including base dependence (test 25).

