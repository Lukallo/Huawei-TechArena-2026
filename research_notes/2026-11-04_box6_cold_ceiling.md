# box6 cold-user ceiling diagnostics (2026-11-04 17:26 / 17:35 UTC)

Two reads on the 8 calibrated v6q twins (`box/work/twin6q` + s7,s8,s9,s18,s19,s20,s21), same val rows:
first event per user in [C4, C4+DAY), within-event pos-anchored AUC by pre-cut activity group
(0 / 1-2 / 3-5 / 6+ events before C4). The count of click events per twin: 874 / 3,322 / 5,416 / 12,430
(g0/g1-2/g3-5/g6+ in the first twin; the 35,040 val events include the 37 % no-click events).

## Read 1 (17:26): true taste vs Rocchio estimate (`box/box6_cold_ceiling.py`)

| score | g0 | g1-2 | g3-5 | g6+ | pooled 0-2 | pooled 0-5 |
|---|---|---|---|---|---|---|
| pure taste, TRUE Ut.Vt | 0.9091 | 0.9081 | 0.9084 | 0.9087 | 0.9083 | 0.9083 |
| pure taste, Rocchio Ue.Vhat | 0.7052 | 0.7521 | 0.7912 | 0.8181 | 0.7425 | 0.7699 |
| TRUE U, estimated Vhat | 0.8486 | 0.8429 | 0.8493 | 0.8478 | 0.8441 | 0.8470 |
| estimated U, TRUE V | 0.7379 | 0.7971 | 0.8399 | 0.8734 | 0.7849 | 0.8159 |

- The latent taste signal does not weaken for cold users (true-taste AUC flat ~0.909).
- The cold loss is user-side estimation; true-user/estimated-item is flat, estimated-user/true-item rises
  with activity.
- The true-vector ceiling is +0.12-0.16 above P5's cold within-event 0.75-0.79, i.e. not a few points,
  but the true U is not recoverable from 0-1 clicks (posterior ~ prior), so this is a model-class ceiling.

## Read 2 (17:35): f24 Bayes-PP with true beta/c (`box/box6_cold_pp.py`)

Estimator copied from `box/box3_r99_f24.py` (exact 11-way MNL z = B u.v + c, vMF importance sampling,
3 runs K=96/96/192, predictive p_i = E_w[softmax_i(u)]), B = twin json beta 6.79196, c = c0 4.00618,
evidence = pre-cut clicks + warm-up clicks (h_ts < T0), rows = the twin's val events.

| arm | g0 | g1-2 | g3-5 | g6+ | pooled 0-2 | pooled 0-5 |
|---|---|---|---|---|---|---|
| (a) Rocchio Ue.Vhat (read 1) | 0.7052 | 0.7521 | 0.7912 | 0.8181 | 0.7425 | 0.7699 |
| (b) PP with Vhat | 0.7023 | 0.7531 | 0.7922 | 0.8194 | 0.7426 | 0.7705 |
| (c) PP with TRUE V | 0.7643 | 0.8250 | 0.8616 | 0.8862 | 0.8125 | 0.8401 |
| (b) - (a) | -0.0029 | +0.0010 | +0.0010 | +0.0013 | +0.0001 | +0.0006 |
| (c) - (b) | +0.0620 | +0.0719 | +0.0694 | +0.0668 | +0.0699 | +0.0696 |

Marla's declared rule (17:27):
- (c) - (a) for 0-2 = +0.070 > +0.02 -> **not the evidence floor**;
- (c) - (b) large (+0.070) with (b) - (a) ~0 -> **the lever is item-vector precision for cold users**
  (wolf's R178 bootstrap V), not a cold-specialist user model.

Caveats, declared:
- The f24 likelihood is the simplified `B u.v + c`; the generator also has group-mix, within-group taste and
  repeat terms, so (c) is the best in the f24 model class, not the exact generator posterior.
- The read is within-event ranking only. f24's real-data gain is largely event-level; this table does not
  rule out an event-level f24/cold offset.
- Group counts in the JSON are all val events; AUC denominators are events with >=1 click.
