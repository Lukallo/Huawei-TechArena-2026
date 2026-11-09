# L33 refit risk audit (2026-11-02 09:28)

Refit recipe R = `fit48_rank_all` (Caruana 48, rank columns, all 18); folds = L31's 40 outer halves.

- (1) held-out gain R - fixed: +0.00023 SE 0.00001 (40/40 > 0). Full-val in-sample: refit 0.81837, fixed 0.81802 -> honest refit ~0.81825; in-sample air +0.00011 (quote the honest number, never the in-sample one).
  optimism (train-test gap of R minus that of fixed): +0.00015 SE 0.00001; rule <= 0.5 x gain = +0.00011: FAIL. Full-val refit weights: {'tsfx24g': 4, 'mnlx_lsf_k24_seed0': 2, 'mnlx_tsf_k16_seed0': 4, 'mnlx_tsf_k20_seed0': 4, 'mnlx_warm_k12_seed0': 1, 'tsfx16g': 3, 'lsfx24g': 1, 'k20r5lw6g': 6, 'l15_l1xm': 1, 'rggen': 2, 'rgxe': 9, 'l15_l14hxm': 11}
- (2) swap arm (fixed, rglgb's weight moved to rgxe) - fixed: +0.00016 SE 0.00000 (40/40); carries 0.70 of the refit gain (structural (>= 2/3)).
- (3) e_ts cross-fit (Caruana 48 on one half of the day, fixed on the same rows): early->late +0.00023, late->early +0.00032; rule both >= +0.00005: PASS. Weight L1 drift early vs late 0.542 vs complementary random halves 0.812 (x0.67); rule <= 2x: PASS.
- (4) L19 paired bootstrap (B 400, 30% rows), full-val refit vs fixed: val d +0.00034, SE_public 0.00011, SE_private 0.00007; P(private < 0 | d = +0.00023) 0.001 (at d = +0.00021: 0.002); rule <= 0.05: PASS.

**Verdict: a check failed -> ship the L31 bagged/shrunk file** (L31 pick `bag192_probit_all`, fallback `bag96_probit_all`).

Write step: recipe `bag48_probit_all` -> `box_best_2nov.csv` (full-val in-sample 0.81838, NOT the expectation; nested d vs R +0.00002 SE 0.00000); rank corr vs box_r7joint_refit.csv 0.99985 (this script's full-val R vs it: 0.99986, ~1.0 unless a column changed). Paired vs refit: val d +0.00001, SE_public 0.00002, SE_private 0.00002.
