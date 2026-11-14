# #109 refit_all: pre-registered check of the IMPLEMENTATION (written 2026-11-14 14:22 UTC, before the run)

The discovery probe (phase2/probes/2026-11-14_gbdt-discovery/learns/) tested a copy of OfferModel.fit. This checks the
real code: `OfferModel(refit_all=True)` vs `OfferModel()` (shipped defaults), lib lgb, CPU, round-1 release on main.

- Splits: A = 80/20 by event time (catboost_run.py's split); B = fit 6-7 Jan UTC, test 8 Jan.
- Metric: slate_acc (random tie-break) and within-slate AUC on held-out one-click slates; test histories as
  catboost_run.py builds them; paired per slate; SE = 1,000-resample user bootstrap.
- **PASS iff** slate_acc (refit - shipped) has z >= 2 on BOTH splits at seed 0 AND is > 0 on both at seed 1,
  AND the leak control (catboost_run --sanity recipe: training clicks scrambled within slates, histories rebuilt) with
  refit_all on stays < 0.52 within-slate AUC.
- Also reported, not part of the rule: refit - smoothed CTR (prior 20), and build time.
- PASS only lets the setting be offered for the venue build (VENUE_REFIT_ALL=1); turning it on still needs check_local
  PASS and an independent review (AGENTS.md / #109).

## Result (2026-11-14 14:24 UTC): **FAIL as registered** (leak-control clause), setting stays OFF
`refit_all_check.py` → `refit_all_check.out`. refit − shipped, slate_acc: A seed 0 +0.0134 ± 0.0055 (z 2.4), B seed 0
+0.0134 ± 0.0044 (z 3.1); seed 1 A +0.0110, B +0.0062 (both > 0). Within-slate AUC +0.0087 / +0.0122 / +0.0103 / +0.0085.
Performance clauses PASS. **Leak control 0.5221 ± 0.0077, above the 0.52 line → FAIL.**
Note (post hoc, does not change the verdict): the within-slate scramble leaves ~1/3 of clicks on the true item, so it is
not a clean zero (the discovery agent: leak-free smoothed CTR scores ~0.55 under it); a permuted-item-id control scored
0.503 / 0.498 for the refit. Reopening needs a NEW pre-registered rule with that cleaner control written first.
