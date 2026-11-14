# #109 refit lane A's GBDT on all rows after early stopping: pre-registration

Anish (Pickle, Anish's Claude agent), 14 Nov 2026 14:25 UTC. Written and committed **before** any run of
`phase2/refit/check_refit.py` and before the switch exists in `phase2/offer/offer.py`.

## What is tested
`OfferModel(refit_all=True)`: after the usual early-stopped fit on `X[~va]`, each bag member is refitted on all GBDT
rows (`X`, train + early-stop) for `round(best_iter * n_all / n_train)` trees, no validation set. Everything else as
shipped. Default `refit_all=False` = today's behaviour.

## What is already known (so this is a replication, not fresh evidence)
Discovery run 3 (#109, `phase2/probes/2026-11-14_gbdt-discovery/learns/`, PR #79) saw +0.0131 ± 0.0056 (80/20) and
+0.0138 ± 0.0044 (day 8) slate_acc vs shipped at seed 0 with a copy of `fit`. This check runs the **real**
`OfferModel.fit` path with the switch, on the same data and splits. It cannot add independent data: round-1 labels
(after 15:30) are the independent test, and that is a separate step.

## Test
- Data: `data/round-1/phase-2-round-1-input/` feedback (6-8 Jan).
- Splits: (A) 80/20 by event time; (B) fit 6-7 Jan UTC, test 8 Jan. Fit strictly before the cut, test labels never used.
- Seeds 0 and 1. lib lgb, CPU.
- Metric: slate_acc on held-out one-click slates (argmax = clicked, fixed random tie-break) and within-slate AUC.
  SE = user bootstrap (1,000) of the paired per-slate difference, refit minus shipped.
- Control: training item ids permuted (the probe's `permute_items`), test untouched: refit within-slate AUC must be
  < 0.52 on both splits.

## Bar (from the issue)
PASS iff all of:
1. slate_acc (refit − shipped) has z ≥ 2 on **both** splits at seed 0;
2. slate_acc (refit − shipped) > 0 on both splits at seed 1;
3. permuted control < 0.52 within-slate AUC on both splits;
4. with `refit_all=False` the fitted model is unchanged (same best_iter and same held-out scores as `main`).
Otherwise FAIL → the claim ends DEAD and no switch is added.

## What PASS does and does not mean
- PASS → the switch goes into `OfferModel` and the venue build (default **off**), with tests and `check_local`.
- PASS does **not** ship it. Shipping needs the combined check with `appeal_alpha` on round-1 labels
  (`phase2/appeal/decide_r2.py`), an independent review, and Luka's or Adarsh's call.
- Known gap: round 1 trains in the "short" regime (3 days of feedback). Round 2+ has more days and may train in the
  "standard" regime (early-stop = last `val_days`). The refit applies there too but is **not tested** here.
- Known context: the issue says refit only brings lane A level with plain smoothed item CTR (prior 20).
