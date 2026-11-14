# Uncertainty-gated blend: pre-registered (written 2026-11-14 14:24 UTC, before the run)

Per (row, item), on the logit scale:
- LightGBM: z_l = mean over 5 OfferModels (seeds 0-4, shipped defaults, lgb, CPU) of logit p; sigma_l = their SD.
- CTR: smoothed CTR (prior 20); sigma_c^2 = 1/a + 1/b with a = clicks + 20 g, b = non-clicks + 20 (1 - g) (Beta
  posterior, delta method on the logit).
Blends (weights CROSS-FITTED on the test day: chosen on a random half of users by mean within-slate AUC, scored on the
other half, swapped, 5 repeats; same as gated.py):
- global : one w for all rows (reference)
- ivar   : w_row = k sigma_l^2 / (k sigma_l^2 + sigma_c^2) weight on CTR; k from a log grid 10^-2 .. 10^4
- ratio  : w per quartile of log(sigma_c / sigma_l) (quartile edges from the fit half), grid 0 .. 1
Split B (fit 6-7 Jan, test 8 Jan, clicked one-click slates, histories from the fit period) primary; split A (80/20)
secondary. SE = 1,000-resample user bootstrap.
**PASS iff** ivar or ratio beats BOTH the global blend and plain CTR on slate_acc with z >= 2 on split B AND > 0 on
split A. Otherwise FAIL (the uncertainty carries no routing information beyond one global weight).

## Result (2026-11-14 14:26 UTC): **FAIL** (uncert.out)
Split B: ivar vs CTR slate_acc −0.0006 ± 0.0027, vs global +0.0006 ± 0.0026; ratio vs CTR −0.0002 ± 0.0029, vs global
+0.0010 ± 0.0026. Split A: ivar vs CTR +0.0007 ± 0.0029, ratio −0.0021 ± 0.0049. The ivar scale chosen was k ≈ 1,100 / 3,900,
which puts ~99 % of the weight on CTR on almost every row: the uncertainty routes everything to CTR.
