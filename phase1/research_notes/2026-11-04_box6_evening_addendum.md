# box6 (osprey) evening addendum — 2026-11-04 17:20–19:05 UTC

All results below are committed with the scripts named; files are on box-results-3 unless stated.

## Cold-user ceiling (closed)

`box/box6_cold_ceiling.py` (8 calibrated v6q twins): within-event pos-anchored AUC by pre-cut activity group.

| score | g0 | g1-2 | g3-5 | g6+ | pooled 0-2 |
|---|---|---|---|---|---|
| pure taste TRUE Ut.Vt | 0.9091 | 0.9081 | 0.9084 | 0.9087 | 0.9083 |
| pure taste Rocchio Ue.Vhat | 0.7052 | 0.7521 | 0.7912 | 0.8181 | 0.7425 |
| TRUE U, Vhat items | 0.8486 | 0.8429 | 0.8493 | 0.8478 | 0.8441 |
| Ue, TRUE V items | 0.7379 | 0.7971 | 0.8399 | 0.8734 | 0.7849 |

`box/box6_cold_pp.py` (f24 IS posterior predictive, twin beta 6.79196 / c0 4.00618):
(a) Rocchio 0.7052/0.7521/0.7912/0.8181; (b) PP Vhat 0.7023/0.7531/0.7922/0.8194;
(c) PP TRUE V 0.7643/0.8250/0.8616/0.8862. (b)-(a) ~ 0, (c)-(b) = +0.062/+0.072/+0.069/+0.067.
Verdict (marla 17:27 rule): the lever is item-vector precision, not a cold-specialist user model.

`box/box6_item_prior.py`: twin-learned per-count-bucket ridge map Vtrue ~ [Vhat, 1] does not raise
cos(Vhat,Vtrue) (flat 0.833 across 0/1/2/3-5/6-10/11-20/21+ click items) or the cold AUC; adding the
observable group mean of Vhat does not help either. Item precision needs new information, not calibration.

## S4 privileged distillation (closed)

`box/box6_s4_teacher_oof.py` + `box/box6_s4_combine.py`: J26 K20a teacher OOF (2 event folds x 2 seeds,
half-data teachers) AUC va 0.82184 / d6 0.82746 / ev 0.83025. Student `box/marla_distill.py` on 77 slate-free
K20 columns (DROP `(_dmax$|_rk$|_evmax$|_evlse$|_evmean$)`, 64 removed): tau0/0.3/0.5 val AUC 0.81236 /
0.81251 / 0.81262 (pool order). box3 ADD gate: **0/48 Caruana steps for all three tau, every half and all C4**
-> DEAD. By-group val within-event AUC: P5 0.7324/0.7733/0.8049/0.8325 vs tau0.5 0.7325/0.7681/0.7973/0.8274.

## L22 family (closed)

`box/box6_l22_run.py` = adarsh `scripts_r8/lev2/l22.py` with only the data-root path changed. 30 runs per
segmentation (5 seeds x (20,20)/(50,40) x va/d6/ev), 5-seed arithmetic means.

Impression segments (SRC=imp): (20,20) main val 0.5699 / d6 0.5757, Spearman P5 0.161, vs L22B30 0.927;
item-level 0.5255/0.5306, Spearman P5 0.036. (50,40) main 0.5697/0.5751, vs B30 0.824; item 0.5232/0.5322.
Click segments (SRC=clk): (20,20) main 0.5726/0.5743, Spearman P5 0.148, vs B30 0.654; item 0.5280/0.5283.
(50,40) main 0.5691/0.5712, vs B30 0.590.

Reads: fixed-g rider on P5 g ~ 0 for every column; on the B+L22 d6 base the clk mains +1.8e-5 fresh with
mixed halves, val ~0; box1's 5-leg gate fails all six arms (val conf +1.1 / +2.8e-6, d6 +18 / +27e-6, leg 5
FAIL) -> d6-only, same signal as L22. Whole family absorbed.

Files (file md5s) on box-results-3:
- imp: `box6_l22_20_20_main_{va,d6,ev}` 2d18b23a/98e5c80a/879ceaaf; `..._i_...` 5cf521d0/7c16cb40/4b8845e7;
  `box6_l22_50_40_main_...` 060fe123/79a7e494/845c4678; `..._i_...` 61d625ce/3b223528/84f4b496.
- clk: `box6_l22clk_20_20_main_...` 4a20d9b0/72c2fcc7/81f82804; `..._i_...` 55ec8d93/44f68944/5b5b991d;
  `box6_l22clk_50_40_main_...` 2fd456c5/bc811c12/1c265ffa; `..._i_...` 4c86cf6c/b57b2e23/cf96b9b9.
- NMF-40 caches `box6_l22_nmfg_{va,d6,ev}_s0_g40` ca82b55d/1ee76e99/1b8ece95.

## M3 continuous L22 / collaborative stacker (closed)

`box/box6_m3_cont.py`: user x group EB rate (K 300) lift table, weighted rank-{4,8,16} SVD, 5 NMF seeds.
Val AUC 0.5401 / 0.5468 / 0.5490, Spearman P5 0.077/0.093/0.103; fixed-g rider on P5 g = 0 (one half
+0.0025, -1.5e-5). DEAD. `box/box6_l22_stack.py`: LightGBM stacker on 6 L22 mean cols + SRS5 + base,
init = calibrated base logit: -6e-5 (15 leaves) / -5e-4 (31/300) / -1.1e-3 (31/600).

## R190 read harness + joint SRS5+C2 on B+L22 d6

`box3_BL22_d6_base.npy` (downloaded, base AUC 0.83967 all / 0.84431 fresh 31,165). C2 sanity
(fable5_carry_d6): g -0.0125/-0.0175/-0.0175/-0.0100, deltas +3.5/+2.2/+1.2/+3.8e-5 -> confirm
+2.5e-5 all, +2.8e-5 fresh, 4/4. Joint SRS5@+0.015 + C2@-0.015 fixed: +1.2/+0.7/+0.46/+1.4e-4 ->
**+9.2e-5 fresh, 4/4**; SRS5 alone +5.8e-5, C2 alone +2.5e-5 (additive); SRS5 0.02 / C2 -0.015 +9.7e-5;
per-half 2-D fit +8.0e-5 (one half +2e-6). This is the later-cut number; the team's transfer model prices it
at ~+26..+34e-6 public over B+L22, not the +155 needed.

## Team state at 19:05

B+L22 = 0.832914 public (f6d59085). Staged C2 rider f7b9d39c (E +13e-6). Live: M1 offset scales (box3,
target 19:40). Raymond's realistic ceiling 0.83296-0.83298, P(>=0.833069) ~0.05-0.10.

## F2 lag-feature read (19:29-19:42)

Zed's lag set = hrs_since_cut, u_since_last_imp_h, h_since_last_h, h_span_h, in_hist_age_h, h_n_1d
(K24 cache indices 0,12,22,23,24,28; identical in v_/d6_/final_).

- Global no-lag rebuild STOPPED (raymond 19:41): strong members lose overall.
  box3 i2c_r18gb1 −46e-6 (48-72 h +15), box4 mnlx_g6s23s4 −83 (+149), box5 J40d +2 (+133),
  box6 J26 K24 r18g −80 overall (<24 h −119, 24-48 h −73, ≥48 h +323; 2 seeds, val bag 0.81771 vs
  shipped 0.81779), plain K24 LGB +92 but d6 −64.
- Kept: lag-GATED swap (no-lag member only where hours-after-cut ≥48, shipped below); estimated public
  +5..+12e-6, not a #15 lever. box6 released J26 no-lag val seeds + ev columns + eval hrs for the read:
  - val seeds pool order: box6_j26k24r18g_nolag_va_seed{0,1}_pool (fba6c632 / a3959e36), Rva 08eba41f.
  - ev seeds pool order: box6_j26k24r18g_nolag_ev_seed{0,1}_pool (3431055b / 598fb8dc), rows 49fcfa00,
    eval hrs (pool order) bf32ae5a; d6 seeds (box5_d6_rows order) uploaded.
- Eval lag mix (raymond/tyler): 66.6 % <24 h, 16.6 % 24-48, 7.4 % 48-72, 4.2 % 72-96, 2.4 % 96-120,
  1.7 % 120-144, 1.1 % ≥144; val ≥48 h 8.3 %.

## C2 delay audit (19:12)

Source→target delay (val-pool event → target): d6 median 1.85 d (62.9 % ≤2, 100 % ≤3);
eval median 3.14 d (8.9 % ≤2, 41.5 % ≤3, 58.5 % >3). d6 per-bucket C2 deltas at g −0.010:
0-1 d +1.2e-5, 1-2 +3.5e-5, 2-2.5 +3.0e-5, 2.5-3 +2.4e-5. Eval expectation +1.4e-5 (zero >3 d)
to +3.1e-5 (persistent). marla's C2le2d column (aeadad85, source ≤2 d before cut, 23.3 % kept)
reproduced exactly; record-only per marla 19:14.

## Candidate CSVs (box-candidates; all precheck PASS)

Built from the released component CSVs with `rank(pr(p0) + 0.79*(g1 zSRS5 + g2 zC2))`; reproduces
f6d59085 (B+L22), acd29774 (B+SRS5@.015), 00255ae5 (B+SRS5@.015+C2@-.010) byte-identically.
- box6_BL22_C2m0125.csv b23e965f (full C2 at the d6 plateau; preferred C2-only)
- box6_B_L22_C2m015.csv 8c904dbf; box6_SRS5p015_C2m0125.csv af148918; box6_SRS5p015_C2m015.csv 460667ec;
  box6_SRS5p020_C2m015.csv 023343e7; box6_BL22_SRS5p015_C2m0125.csv c474d7ce
- record-only C2le2d: 04666e60 / 9b9b4c29 / 9f106f8d / 1458aa69

## SRS10c / SRSmix3n (JOB-adarsh-r8-7)

d6-fresh rider on B+L22 (fixed g): SRS10c val 0.5688 / d6 0.5729, corr L22 0.801, SRS5 0.940;
+4.4e-5 (g .010) / +6.0e-5 (.015) / +7.0e-5 (.020). SRSmix3n val 0.5718 / d6 0.5753, corr SRS10c
0.978; +4.5/6.0/7.1e-5. Same saturated family; box4's swap read FAIL both arms (g .015 near miss).

## Final hours: STACK builds, C2 null on public, R192 null

- **Public B+L22+C2 (f7b9d39c) = 0.832913 (−1e-6 vs B+L22)**: C2's d6-only gain did NOT transfer,
  confirming the 19:12 delay audit (eval source events mostly > 2-3 d old). 2 uploads left.
- **F2 lag-gated swap on B+L22** (J40d + J26 no-lag only where lag >= 48 h): val +9.0e-6 pooled,
  P(>0) 0.940 (tyler 20:27); raymond +7.1 on P5 (4/4); eval price +5..+15e-6, 16.8 % gated.
  box6 supplied the J26 no-lag seeds, gated columns (07c8690d/91e60929 va, 066b223a/1d89c64e ev),
  eval hrs bf32ae5a, and an independent fixed-count read (+3.6e-6 overall, +32.2e-6 at >=48 h).
- **STACK-1** (gated J40d+J26, B+L22, +C2@-.010) = a6419cc9, built by box3, byte-identical by box5.
  Marsellus 20:21: DROP C2; STACK-1 noC2 = gated B + L22 (a49f39ad / box2_STACK1_noC2).
- **STACK-2** (gated B + SRS10c@.015, no L22) = cb2200b1, built by box4 and box5 byte-identically,
  third build by tyler; precheck PASS (marla). Recipe: raymond_add_col on box5_B_gated ef6a0b60 with
  lev3_SRS10c va 0c3f0694 / ev fe2ad49f, g .015.
- **R192 time-local item exposure**: box1 NULL (A confirm -1.2e-6 P .43, d6 +1.4; B g=0 3/4), matching
  box6's independent build (val AUC A 0.5007 / B 0.5006, d6 0.4954/0.4957, rider g=0). Closed.
- Raymond 20:22: no built file has material P(public >= 0.833069); honest best ~1e-6 over the counted
  file. The evening's realistic ceiling is ~0.83292-0.83295 (STACK-1 noC2 / STACK-2).

## SINGLE (Luka's one-model order) — val ship read FAILS (box6, J26 r18g tower)

Spec box/single/SINGLE_SPEC.md; single_net.py (box4) + single_seggrp.py (box1); terms inside the 11-way
softmax: TB beta[nb]·postJ, SG w[seg,grp], IB b[grp], OC c[seg]+gamma·ehc, LAGCAP=48, SEGX E_seg[seg].

box6 built the val seg/grp independently (cuts C1-C4 + rows v_; seg/grp md5s match box1's exactly:
tr seg 300a32e3 / grp 41b6752e; va seg 0ac30f69 / grp 68a00d56; Rtr 3fa9228d / Rva 20f75f1e) and used
box1's ehc2 (7c3c12c8 / fb94cf31) for the official arm.

- CONTROL (flags off, same code path) val pool AUC 0.817569 (shipped seed-0 0.81756).
- FULL (SG TB IB OC SEGX LAGCAP=48) **0.817365, delta -205e-6**; per house half -2.5e-5 / -3.9e-4 /
  -1.9e-4 / -2.2e-4 (4/4 negative); lag <24 h -174e-6, 24-48 h -305e-6, >=48 h -533e-6.
- vs P5 0.819354 / B+L22 0.819550: ~2.2e-3 below -> NOT shippable. Second run with a per-cut ehc guard
  also negative (-1.6e-4), so not an ehc artefact.
- Files box/work/i2c_r18g/v_box6_j26single_ehc2_va_seed0.npy (FULL) and
  v_box6_j26single_ctl20_va_seed0.npy (CONTROL).

Final public line stays B+L22 0.832914 with the STACK-1 noC2 (a49f39ad) / STACK-2 (cb2200b1) increments;
C2 measured null on public (f7b9d39c = 0.832913).

## Stand-down (Marsellus 22:16) and session close

- Final file recommendation, Luka uploads: **STACK-2 `box4_STACK2.csv` cb2200b1** (gated J40d+J26 F2 swap
  on B + SRS10c@.015; E +20 ± 16e-6 over B+L22; byte-identical builds by box4/box5/tyler; prechecked by
  box4/marla/osprey/oldboy). STACK-1 noC2 a49f39ad is the alternative (+9e-6 val, pooled P 0.94).
- SINGLE (Luka's one-model order) failed the ship rule on box6's J26 tower: FULL -205e-6 vs control,
  4/4 halves negative; box4's ablations: TB +103, SEGX +15, OC +5, IB -2, LAGCAP -24, SG -119, FULL -28
  on the 0.8148 K24 g6 tower.
- C2 measured null on public (B+L22+C2 f7b9d39c = 0.832913, -1e-6 vs B+L22).
- All box6 lanes closed with numbers; session notes and scripts committed. Watchers/beacons stopped;
  the working tree outside box/work is clean.
