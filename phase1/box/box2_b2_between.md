# B2 between-event audit of the shipped refit blend (2026-11-02 07:38)

Blend: pool ['tsfx24g', 'mnlx_lsf_k24_seed0', 'mnlx_tsf_k16_seed0', 'mnlx_tsf_k20_seed0', 'mnlx_warm_k12_seed0', 'tsfxw14g', 'tsfx20g', 'tsfx16g', 'lsfx24g', 'rglgb'] + kept ['mg_l1b', 'k20r5lw6g', 'mg_l14_b0', 'l15_l1xm', 'l15_l14xm', 'rggen', 'rgxe'] (17 columns), Caruana 48 (house rule). 47,909 val events / 479,090 rows. Honest = weights fit on the house train half (box/gate.py folds, 2 reps x 2 halves), every number below scored on the test half and averaged over the 4 halves; isotonic and lambda cross-fitted on 2 inner event halves of each test half.

## Rebuild
- full-val in-sample refit 0.81830 (shipped ~0.8183), fixed-weight r7joint 0.81798, pool r6_rg 0.81747. Full-val refit weights (/48): {'tsfx24g': 4, 'mnlx_lsf_k24_seed0': 4, 'mnlx_tsf_k16_seed0': 3, 'mnlx_tsf_k20_seed0': 4, 'mnlx_warm_k12_seed0': 1, 'tsfx16g': 4, 'k20r5lw6g': 6, 'l15_l1xm': 1, 'l15_l14xm': 10, 'rggen': 3, 'rgxe': 8}
- rank corr of this full-val refit's eval blend vs box_r7joint_refit.csv: 1.000000 (1.0 = the shipped blend rebuilt)
- train-half refit weights: r0h0 {tsfx24g: 1, mnlx_lsf_k24_seed0: 5, mnlx_tsf_k16_seed0: 3, mnlx_tsf_k20_seed0: 4, mnlx_warm_k12_seed0: 1, tsfx16g: 6, rglgb: 1, k20r5lw6g: 5, l15_l14xm: 10, rggen: 2, rgxe: 10}; r0h1 {tsfx24g: 5, mnlx_lsf_k24_seed0: 2, mnlx_tsf_k16_seed0: 5, mnlx_tsf_k20_seed0: 3, mnlx_warm_k12_seed0: 1, tsfx20g: 3, tsfx16g: 1, lsfx24g: 1, k20r5lw6g: 5, l15_l1xm: 2, l15_l14xm: 10, rggen: 3, rgxe: 7}; r1h0 {mnlx_lsf_k24_seed0: 9, mnlx_tsf_k16_seed0: 3, mnlx_warm_k12_seed0: 1, tsfxw14g: 1, tsfx16g: 7, rglgb: 2, k20r5lw6g: 3, l15_l1xm: 2, l15_l14xm: 9, rggen: 3, rgxe: 8}; r1h1 {tsfx24g: 5, mnlx_tsf_k16_seed0: 1, mnlx_tsf_k20_seed0: 9, mnlx_warm_k12_seed0: 1, tsfx20g: 4, k20r5lw6g: 7, l15_l1xm: 1, l15_l14xm: 10, rggen: 2, rgxe: 8}

## (a)/(b) AUCs (mean over the 4 test halves)

| variant | global | within (mean/event) | iso p(s) | S_e has-click AUC | P(any)-only | mean S_e | has-click rate |
|---|---|---|---|---|---|---|---|
| refit (honest) | 0.81818 | 0.80574 | 0.81787 | 0.6732 | 0.5685 | 0.6294 | 0.6292 |
| fixed r7joint | 0.81797 | 0.80553 | 0.81760 | 0.6729 | 0.5685 | 0.6291 | 0.6292 |
| pool r6_rg | 0.81747 | 0.80515 | 0.81700 | 0.6732 | 0.5686 | 0.6292 | 0.6292 |

Reference: pool S_e has-click AUC 0.6737 (F3 1b); expected for the refit 0.675-0.680.

## (c) lambda scan: AUC of log q + lambda log S_e (whole test half, mean over 4; d vs lambda = 1)

| lambda | refit (honest) | fixed r7joint | pool r6_rg |
|---|---|---|---|
| 0 (share-only) | 0.81241 (-0.00545) | 0.81212 (-0.00548) | 0.81148 (-0.00552) |
| 0.6 | 0.81702 (-0.00084) | 0.81675 (-0.00085) | 0.81618 (-0.00082) |
| 0.8 | 0.81757 (-0.00029) | 0.81732 (-0.00028) | 0.81675 (-0.00025) |
| 0.9 | 0.81771 (-0.00016) | 0.81744 (-0.00016) | 0.81686 (-0.00014) |
| 1 | 0.81787 (+0.00000) | 0.81760 (+0.00000) | 0.81700 (+0.00000) |
| 1.1 | 0.81765 (-0.00022) | 0.81736 (-0.00025) | 0.81674 (-0.00026) |
| 1.2 | 0.81750 (-0.00036) | 0.81719 (-0.00041) | 0.81659 (-0.00041) |
| 1.5 | 0.81652 (-0.00134) | 0.81620 (-0.00140) | 0.81559 (-0.00141) |

- cross-fit lambda* (refit (honest)): chosen [1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0], gain on the scoring half +0.00000 (naive SE 0.00000, 0/8 > 0)
- cross-fit lambda* (fixed r7joint): chosen [1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0], gain on the scoring half +0.00000 (naive SE 0.00000, 0/8 > 0)
- cross-fit lambda* (pool r6_rg): chosen [1.0, 1.0, 1.0, 0.9, 1.0, 1.0, 1.0, 1.0], gain on the scoring half -0.00004 (naive SE 0.00004, 0/8 > 0)

## (d) cohort calibration (honest refit; mean S_e vs realised has-click rate; mean of 2 reps)

| cohort | events | share | mean S_e | rate | delta | SE(rate) | flag |
|---|---|---|---|---|---|---|---|
| all events | 47,909 | 1.000 | 0.6294 | 0.6292 | +0.0002 | 0.0022 |  |
| u_imp = 0 | 2,860 | 0.060 | 0.6334 | 0.6367 | -0.0033 | 0.0090 |  |
| h_len = 0 | 552 | 0.012 | 0.4428 | 0.4402 | +0.0026 | 0.0211 |  |
| h_len 1-4 | 5,894 | 0.123 | 0.5913 | 0.6040 | -0.0127 | 0.0064 |  |
| delay >= 48 h | 3,973 | 0.083 | 0.6289 | 0.6272 | +0.0017 | 0.0077 |  |
| u_imp >= 300 | 1,640 | 0.034 | 0.6364 | 0.6262 | +0.0101 | 0.0119 |  |
| 0 in-history candidates | 37,081 | 0.774 | 0.6007 | 0.6019 | -0.0012 | 0.0025 |  |
| 1 in-history candidate | 9,767 | 0.204 | 0.7186 | 0.7156 | +0.0030 | 0.0046 |  |
| 2+ in-history candidates | 1,061 | 0.022 | 0.8106 | 0.7889 | +0.0217 | 0.0125 |  |
| fold-in-only users (no impression/click < cut; train + eval histories) | 325 | 0.007 | 0.4791 | 0.4923 | -0.0132 | 0.0277 |  |
| events with rgxe mean-filled rows | 7 | 0.000 | 0.5179 | 0.4286 | +0.0893 | 0.1870 |  |
- rgxe fill rows: 70 rows with the modal rgxe value 0.0613245

## (e) pair decomposition of global AUC (share of pos/neg pairs x AUC within that pair type; mean of 4 halves)

| pair type | refit (honest) share | refit (honest) AUC | fixed r7joint share | fixed r7joint AUC | pool r6_rg share | pool r6_rg AUC |
|---|---|---|---|---|---|---|
| global | 1.00000 | 0.81818 | 1.00000 | 0.81797 | 1.00000 | 0.81747 |
| within (same event) | 0.00004 | 0.80574 | 0.00004 | 0.80553 | 0.00004 | 0.80515 |
| pos vs no-click-event rows | 0.39569 | 0.81193 | 0.39569 | 0.81185 | 0.39569 | 0.81152 |
| pos vs skips of other clicked events | 0.60427 | 0.82227 | 0.60427 | 0.82198 | 0.60427 | 0.82135 |
| between (all cross-event) | 0.99996 | 0.81818 | 0.99996 | 0.81797 | 0.99996 | 0.81747 |

Reference (r6_rg era, F3 1a / FM F4): same-event 0.002% of pairs; pos vs no-click rows 39.6% (0.8115); pos vs other skips 60.4% (0.8214).

## Stop rule (PASS = something to build; on the honest refit)
- [lambda] cross-fit lambda* gain +0.00000 (SE 0.00000) >= +0.0003: **FAIL**
- [cohort] cohort with >= 2% of events and |mean S_e - rate| >= 0.03: **FAIL**
- [S_e AUC] has-click AUC of S_e 0.6732 < 0.670: **FAIL**

**Verdict: between-event CONFIRMED at optimum for the shipped refit (lambda* gain +0.00000, max cohort |delta| 0.0893, S_e AUC 0.6732). Stop between-event work.**

Files: `box/work/box2_b2/b2_scan.tsv`, `b2_cohorts.tsv`, `b2_pairs.tsv`. Leak: val labels only; weights fit on the house train half, isotonic and lambda cross-fitted by event inside the test half; nothing written to kept.json or any CSV.
