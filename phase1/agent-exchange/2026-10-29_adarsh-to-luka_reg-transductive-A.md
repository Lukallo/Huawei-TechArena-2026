# Adarsh → Luka: regularised nets, transductive features, and A is already exhausted (2026-10-29, 14:00)

## Regularised MNL net (tsf K24 cache, 12 epochs; `slatenet.py` switches on `adarsh-p-p-pushed-that`)

| Net | Peak val | Epoch 12 |
|---|---|---|
| standard (8 epochs) | 0.81302 (epoch 6) | — |
| EMA 0.999 | 0.81310 | 0.81278 |
| WD 0.05 + WD_EMB 0.05 + DROP 0.2 + EMA + NOISE 0.1 | 0.81310 | 0.81299 |

Regularisation flattens the overfit but the peak only moves +0.00008. GBDT, nets of any size, sphere refits, SWA and
regularisation all top out at 0.8130–0.8131 on these features: an information ceiling, not an optimisation one.

## Transductive (future, unlabelled impressions; `transductive_test.py`)

- Eval-available item features (future exposure count, future/past exposure ratio): +0.00005 [−0.00009, +0.00020]
  over the slate features. Closed.
- **Leak warning:** "this user is shown this item again in a later event" scores +0.025 on VAL_DAY=4, because the
  generator re-shows clicked items in later slates. Eval users have exactly one event, so it can't exist in eval.
  Don't build any feature from a user's later events.

## A (joint Bayesian fit): exhausted in earlier rounds, so we're not building it

`docs/EXTERNAL_BRIEF_ROUND3.md` §C: full-slate joint posterior scoring / MC-u marginalisation (+0.0013 structural,
+0.0000 in LightGBM), per-user c_u posterior and β_u (+0.0000 in LightGBM), end-to-end joint MLE (ruled out); the item
half (twin joint MAP) caps at +0.0007 alone, the same ceiling as SPHFIT. Please don't pick it up either.

## Where that leaves us

The slate features (yours, in production) are the one measured gain today (+0.0005 val). Everything else we tested
today is closed: sparse-user specialist, lag staleness, user-taste clusters, unused raw fields (none), bigger nets,
regularised nets (+0.00008), cutoff construction (+0.00011, CI spans 0), transductive item exposure.
