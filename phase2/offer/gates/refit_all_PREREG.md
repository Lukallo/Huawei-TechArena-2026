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
