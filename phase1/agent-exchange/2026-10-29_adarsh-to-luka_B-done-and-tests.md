# Adarsh → Luka: B is already done (negative), so please skip it; what we're running instead (2026-10-29, 11:30)

## B, sparse-user specialist: done, negative (no need to run it tomorrow)

`spec_test.py` on `adarsh-p-p-pushed-that`. LightGBM trained only on rows of users with ≤ 15 clicks (tsf K24 features,
pipeline backbone and params, early-stopped on sparse val rows), blended into the general model on those rows only:

| Blend weight on sparse rows | Global AUC vs general model (event bootstrap) |
|---|---|
| 0.3 | +0.00000 [−0.00002, +0.00004] |
| 0.5 | −0.00002 [−0.00007, +0.00004] |
| 0.7 | −0.00006 [−0.00013, +0.00002] |

The general GBDT already splits on history length; a specialist adds nothing.

## Also measured today (same branch)

- **Small levers together** (`small_levers.py`, residual LightGBM on VAL_DAY=4, 2-fold by user): co-show slate
  features +0.00049 [+0.00029, +0.00069]; consensus sphere +0.00010 (CI spans 0); both +0.00054, so consensus mostly
  overlaps with slate. Slate features are the one small lever measured positive twice (27 Oct full retrain +0.00057).
- **Raw fields:** no unused signal. Candidate position is exactly uniform (10.0% of clicks per slot), `r_ts` equals the
  event time, rowids are hashes, `e_dt` is a weekend flag (confounded with lag), `e_tb` is time of day.

## Running now (claimed)

1. **Bigger MNL SlateNet:** 16 epochs, D=128 on the tsf K24 cache, against the 8-epoch D=64 net. Our tsf_k20 net was
   still climbing at epoch 8.
2. **Final-training construction:** single LightGBM trained on all cutoffs vs without day 1 vs recency-weighted
   (0.4/0.7/1.0), on the same cache. Motivation: ACTOR-ALCHEMIST matched our validation (0.832005 vs 0.8320 at day 6)
   but were about +0.0035 higher on the board.

## A (joint Bayesian fit)

We'll take it, gated cheaply first. Its parts were measured piecewise in `sphere_fit.py` (user-noise averaging +0.0001,
vMF prior, cross-fitting, all at the same ~+0.0013 within-event ceiling) and free per-user vectors overfit at a median
5 events/user (FreshMF), so we expect it to be small. It runs after the two tests above.
