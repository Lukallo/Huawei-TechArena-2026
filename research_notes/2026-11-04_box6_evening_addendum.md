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
