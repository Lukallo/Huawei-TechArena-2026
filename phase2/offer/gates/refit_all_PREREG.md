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

## Rerun 2: NEW pre-registered rule (written 2026-11-14 14:31 UTC, before the rerun)
Why: the rule above used a within-slate label scramble as the leak control; on 3-item slates it leaves ~1/3 of
clicks on the true item, so a leak-free scorer does not land at 0.5 under it. This rule replaces ONLY the control.
Honest limit: the performance clauses below were already seen in run 1 and the code is deterministic, so this rerun
decides the control clause; the performance numbers are recomputed and must reproduce.

- Control (permuted item ids): every training-period row's item id (slates AND the click histories built from them)
  is mapped through one random bijection of the item ids (seed 0); test-period rows keep their true ids. A model that
  learns only from training data then scores test slates with features belonging to other items -> chance. Run for
  BOTH shipped and refit_all on split A and split B.
- **PASS iff** (unchanged) slate_acc refit - shipped z >= 2 on both splits at seed 0 and > 0 on both at seed 1, AND
  (new) the refit_all within-slate AUC under the permuted-id control is < 0.52 on both splits, AND shipped under the
  same control is < 0.52 on both (the control works on the reference too).

### Rerun 2 result (2026-11-14 14:33 UTC): **PASS** (refit_all_check_rerun2.out)
- Performance (reproduced run 1 exactly): refit − shipped slate_acc A +0.0134 ± 0.0055 (z 2.4), B +0.0134 ± 0.0044 (z 3.1);
  seed 1 A +0.0110, B +0.0062; within-slate AUC +0.0087 / +0.0122 / +0.0103 / +0.0085.
- Permuted-id control, within-slate AUC: A shipped 0.5076, refit 0.5034; B shipped 0.4951, refit 0.4976 (all < 0.52).
- Next before VENUE_REFIT_ALL=1 can ship: build_zip + check_local PASS with the switch on, tests, independent review.

## Withdrawn (2026-11-14 17:09 UTC)
The `refit_all` code was removed from this branch: it duplicates #120 (`short_fixed_rounds` / `VENUE_SHORT_FIXED`,
same mechanism, shipped in round 1) and #111 (Anish, claimed 14:15 on its own branch). Per Luka's and Adarsh's comments
on #109, #120 is the one implementation. Adarsh's 5-seed sweep: the gain shrinks below 2 SE in the round-2 standard
regime. This file and `refit_all_check.py` stay as the record; the check script runs only at commits cd8fed9 .. 16ae299 (rerun 2 ran at 16ae299)
(it needs `OfferModel(refit_all=...)`).
