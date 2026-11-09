# B10 eval-item-mix weighted selection (2026-11-02 22:47)

## VERDICT: **DEAD**

Bars: PASS = weighted fit >= +0.00010 over the unweighted fit on the weighted held-out metric (>= 32/40) and >= -0.00005 plain, or a weighted re-admission >= +0.00010 (4/4); DEAD = both < +0.00005.

## Row weights (label-free, pool va_rowidx order)

Item pre-cutoff clicks (train r_click, e_ts < C4 for val, < C7 for eval) bins ['0', '1-4', '5-19', '20+']: 0: val 0.032 eval 0.007 w 0.219, 1-4: val 0.377 eval 0.183 w 0.485, 5-19: val 0.510 eval 0.590 w 1.157, 20+: val 0.081 eval 0.220 w 2.730. F16: [0.219, 0.485, 1.157, 2.718] (max rel dev 0.0043). Effective n 348,791 of 479,090. `box/work/b10/b10_evalmix_w.npy`. Weighted AUC at w = 1 == plain; = sklearn roc_auc_score(sample_weight) on 23,976 rows: OK.
Fixed-weight base val: plain 0.81802, eval-weighted 0.82692.

## (c) 2x2 nested Caruana-48 (40 outer halves, base = pool + kept, 18 columns)

| comparison | mean | SE | > 0 |
|---|---|---|---|
| weighted fit - unweighted fit | WEIGHTED metric | -0.00002 | 0.00001 | 14/40 |
| weighted fit - unweighted fit | plain metric | -0.00003 | 0.00001 | 13/40 |
| unweighted fit - fixed | weighted metric | +0.00028 | 0.00001 | 40/40 |
| weighted fit - fixed | weighted metric | +0.00026 | 0.00002 | 39/40 |
| unweighted fit - fixed | plain metric | +0.00023 | 0.00001 | 40/40 |
| weighted fit - fixed | plain metric | +0.00020 | 0.00001 | 37/40 |

Fit verdict: no (weighted -0.00002 SE 0.00001 14/40; plain -0.00003).
Full-val shares x100: unweighted {'tsfx24g': np.float64(8.3), 'mnlx_lsf_k24_seed0': np.float64(4.2), 'mnlx_tsf_k16_seed0': np.float64(8.3), 'mnlx_tsf_k20_seed0': np.float64(8.3), 'mnlx_warm_k12_seed0': np.float64(2.1), 'tsfx16g': np.float64(6.2), 'lsfx24g': np.float64(2.1), 'k20r5lw6g': np.float64(12.5), 'l15_l1xm': np.float64(2.1), 'rggen': np.float64(4.2), 'rgxe': np.float64(18.8), 'l15_l14hxm': np.float64(22.9)}; weighted {'tsfx24g': np.float64(12.5), 'mnlx_lsf_k24_seed0': np.float64(4.2), 'mnlx_tsf_k16_seed0': np.float64(14.6), 'mnlx_tsf_k20_seed0': np.float64(6.2), 'tsfxw14g': np.float64(4.2), 'tsfx16g': np.float64(2.1), 'k20r5lw6g': np.float64(10.4), 'l15_l14xm': np.float64(2.1), 'rggen': np.float64(4.2), 'rgxe': np.float64(18.8), 'l15_l14hxm': np.float64(20.8)}; L1 0.333.

## (b) drop-one of the kept set (mg_l18_kept_honest, rule mean >= +0.00005 and >= 2 SE)

| family | unweighted d +- SE (>0) | rule | weighted d +- SE (>0) | rule |
|---|---|---|---|---|
| mg_l1b | +0.00000 +- 0.00000 (0/40) | DROP | +0.00000 +- 0.00000 (0/40) | DROP |
| k20r5lw6g | +0.00003 +- 0.00000 (34/40) | DROP | +0.00001 +- 0.00000 (27/40) | DROP |
| mg_l14_b0 | +0.00000 +- 0.00000 (0/40) | DROP | +0.00000 +- 0.00000 (0/40) | DROP |
| l15_l1xm | -0.00000 +- 0.00000 (16/40) | DROP | -0.00001 +- 0.00000 (5/40) | DROP |
| l15_l14xm | -0.00000 +- 0.00000 (1/40) | DROP | -0.00001 +- 0.00000 (5/40) | DROP |
| rggen | +0.00004 +- 0.00000 (36/40) | DROP | +0.00003 +- 0.00001 (34/40) | DROP |
| rgxe | +0.00009 +- 0.00000 (40/40) | keep | +0.00008 +- 0.00000 (39/40) | keep |
| l15_l14hxm | +0.00004 +- 0.00000 (35/40) | DROP | +0.00002 +- 0.00001 (30/40) | DROP |

## (a)+(d) house gate and B5 re-admission (--b5-only k24g,k20lw6g,k20r5lw10g,^B_,k14r5g,rgch,atu40_lgb,mg_l14_a0,fm_exporesid,rgxl1,rgx)

Nested greedy outer: unweighted +0.00000 SE 0.00000, weighted +0.00000 SE 0.00000.

| candidate | house d (u) | k (u) | readmit (u) | house d (w) | k (w) | readmit (w) | single d (w) +- SE |
|---|---|---|---|---|---|---|---|
| B_fttaste | -0.00000 | 1/4 | 0/20 | +0.00001 | 3/4 | 0/20 | -0.00000 +- 0.00000 |
| B_hist | +0.00000 | 1/4 | 0/20 | -0.00000 | 0/4 | 0/20 | -0.00001 +- 0.00000 |
| B_noexpo | +0.00000 | 1/4 | 0/20 | +0.00000 | 0/4 | 0/20 | -0.00000 +- 0.00000 |
| B_noinit | +0.00000 | 0/4 | 0/20 | -0.00000 | 0/4 | 0/20 | -0.00000 +- 0.00000 |
| B_post | +0.00000 | 0/4 | 0/20 | +0.00000 | 1/4 | 0/20 | -0.00000 +- 0.00000 |
| B_rates | +0.00000 | 2/4 | 0/20 | +0.00000 | 1/4 | 0/20 | -0.00000 +- 0.00000 |
| J13_rgx | +0.00002 | 3/4 | 0/20 | +0.00005 | 4/4 | 2/20 | +0.00003 +- 0.00001 |
| J13_rgx15 | +0.00002 | 3/4 | 1/20 | +0.00005 | 4/4 | 1/20 | +0.00003 +- 0.00001 |
| atu40_lgb | +0.00001 | 3/4 | 0/20 | +0.00000 | 0/4 | 0/20 | -0.00001 +- 0.00000 |
| k14r5g | +0.00000 | 0/4 | 0/20 | +0.00000 | 0/4 | 0/20 | +0.00000 +- 0.00000 |
| k20lw6g | +0.00000 | 0/4 | 0/20 | +0.00000 | 1/4 | 0/20 | -0.00000 +- 0.00000 |
| k20r5lw10g | +0.00002 | 4/4 | 1/20 | +0.00003 | 4/4 | 1/20 | +0.00003 +- 0.00000 |
| k24g | +0.00000 | 1/4 | 0/20 | -0.00000 | 0/4 | 0/20 | -0.00001 +- 0.00000 |
| mg_l14_a0 | +0.00000 | 0/4 | 0/20 | +0.00000 | 0/4 | 0/20 | +0.00000 +- 0.00000 |

Rider (L31 arms under the weighted metric): `box/work/b10/l31w.md`: Pick rule: best mean among arms with mean - 1 SE > 0 vs R; ties (within 1e-05) -> bag, then lower SE. **Pick: `bag48_rank_all`** (+0.00001 SE 0.00000 vs R).

## Decision changes under eval weights

- kept set: no family dropped only under weights
- Caruana weights: full-val L1 share change 0.333 (CHANGED)
- re-admitted: no family re-admitted only under weights
- house gate flips: up none, down none

## Resulting blend vs current

Current = pool + kept, unweighted full-val Caruana-48. New = current set , WEIGHTED full-val Caruana-48 steps: {'tsfx24g': 6, 'mnlx_lsf_k24_seed0': 2, 'mnlx_tsf_k16_seed0': 7, 'mnlx_tsf_k20_seed0': 3, 'tsfxw14g': 2, 'tsfx16g': 1, 'k20r5lw6g': 5, 'l15_l14xm': 1, 'rggen': 2, 'rgxe': 9, 'l15_l14hxm': 10}.
Paired full-val delta (IN-SAMPLE; the honest number for the weight change is (c)'s first row): weighted +0.00001 SE_public 0.00003 SE_private 0.00002; plain -0.00002 SE_private 0.00002.
CSV: `box_b10_evw.csv` (CANDIDATE, not for upload by the box): rank corr vs the current recipe on eval 0.99993, vs submission_r6_rg 0.9972.

Leak: weights = train item click counts strictly before each cutoff (val C4, eval < C7), no label of a scored row (asserted); val labels only in fits/gates as now; no eval labels. Never writes box/kept.json.

Runtime 168.6 min.
