# Best response to the predicted pooled slate - findings (14 Nov, ~16:45 Dublin)

Folder: C:/Users/luka/AppData/Local/Temp/claude/aa3ac8f2a158dced/87e5f0f1-1cd6-4ef3-a3bb-0348b1bbf8d5/scratchpad/r2disc/bestresp/
Scope of every number: emulated round 2 (history = pre-round + round-1 events before day T; test = clicked round-1 rows
>= T whose user has >= 1 valid past click: 6,065 rows at T=4, 12,121 at T=3, 18,241 at T=2). "Shipped" = most-clicked
valid past click, tie -> most recent (reproduced exactly: on-slate 93.06 / LB 53.69 at T=4). SEs = user bootstrap (300).

## Verdict (plain)
The choice model does NOT pass the gate "beats shipped on head-to-head AND lower bound by >= 2 SE at T=4 and T=3".
- Full best response (`mode='model'`): head-to-head +20.7 (SE 4.7) at T=4, +20.5 (SE 3.9) at T=3 - strongly better
  when both picks are on the slate - but lower bound -5.7 (0.4) / -4.7 (0.4), because 21 % of its picks are items rivals
  did not offer (on-slate share 77 % vs 93 %).
- LB-safe variant (`mode='rival'`, may only switch to items rivals offered on > 50 % of the user's slates):
  dLB +0.12 (0.19) / +0.38 (0.19), h2h +2.7 (5.3) / +9.3 (4.3). Within noise.
- BUT the lower bound is the wrong yardstick for this policy, and the measured value of an "added" item says the full
  model gains ~+2.8: see "calibrated estimate" below. Shipping it is a judgment call on that evidence.

## The model (core.py / bestresp.py)
Conditional logit (per-event softmax, numpy Newton, L2=1) on round-1 pooled clicked events, user features as of the
start of the event's UTC day. 20 features per (event, item): ln(1+clicks), clicks/max-clicks, is-top, shown-never-clicked,
never-shown, ln(1+non-clicks), ln(1+losses), smoothed user CTR, clicks among last 5, is-last-click, ln(1+days since last
click), click share, item global win-share logit (leave-one-out), item first-exposure win-share logit (+ x never-shown),
ln(1+global shows), share of the user's pooled slates that contained the item (rival frequency f, our own round-1 offer
excluded), clicks x relmax, tie-at-top flag. Fit: 1-2 s.
Decision per row: predicted rival slate = every item the user saw on pooled slates, included with probability f;
the unseen remainder of the user's mean slate size gets the mean never-seen utility.
P(o) = e^v_o / (e^v_o + sum_{j != o} f_j e^v_j + max(0, sbar - 1 - sum_{j != o} f_j) * e_new).
Candidates = valid past clicks + valid rival-offered items + 3 top first-exposure items + 3 most-shown items of the last
day. Offer argmax P(o) if it beats the shipped pick's P by >= DELTA = 0.10, else the shipped pick.

## Numbers (T=4 / T=3 / T=2; alpha=1, candidates "all")
| policy | on-slate % | on-slate score | LB | dLB (SE) | h2h n, d (SE) | calibrated EST | dEST (SE) | dEST half0 / half1 |
|---|---|---|---|---|---|---|---|---|
| shipped | 93.1 / 92.7 / 92.6 | 57.7 / 55.8 / 53.3 | 53.7 / 51.7 / 49.3 | - | - | 57.9 / 56.2 / 53.5 | - | - |
| model d=0.10 | 76.9 / 77.7 / 78.6 | 62.2 / 60.2 / 55.9 | 47.8 / 46.8 / 43.9 | -5.8 (0.4) / -4.8 (0.4) / -5.2 (0.4) | 290 +20.7 (4.8) / 625 +20.6 (3.8) / 896 +9.5 (3.6) | 60.8 / 59.2 / 54.9 | +2.8 (0.4) / +3.0 (0.3) / +1.3 (0.3) | 2.7/2.9, 3.4/2.6, 1.2/1.5 |
| model d=0.20 | 84.4 / 85.0 / 85.5 | 60.3 / 58.1 / 54.8 | 50.9 / 49.4 / 46.9 | -2.8 (0.3) / -2.2 (0.2) / -2.2 (0.2) | 150 +30.0 (6.2) / 261 +26.8 (6.3) / 387 +14.2 (4.7) | 60.1 / 58.2 / 54.8 | +2.1 (0.3) / +2.0 (0.2) / +1.3 (0.2) | |
| model d=0.30 | 89.5 / 89.6 / 89.6 | 59.0 / 56.6 / 53.8 | 52.7 / 50.7 / 48.2 | -0.9 (0.2) each | 73 +34 (9) / 123 +23 (9) / 151 +9 (10) | | +1.2 / +0.8 / +0.5 | |
| rival d=0.10 | 93.1 / 92.6 | 57.8 / 56.2 | 53.8 / 52.1 | +0.12 (0.19) / +0.38 (0.19) | 221 +2.7 (5.3) / 518 +9.3 (4.3) | | | |
Hyper-parameters (alpha 0.5-1.5, delta 0-0.3, candidate set, gamma off-slate discount) were scanned on all rows; the
chosen point (alpha 1, delta 0.10) has the best dEST on user half 0 at T=4 (2.72, tied with delta 0.05 at 2.71); half 1
confirms (2.92), and T=3 (3.44 / 2.62) confirms too (there delta 0 is higher on half 0, 3.80, but only 1.67 on half 1).

### Calibrated estimate: how the off-slate outcome is modelled
"Off-slate" here only means "no rival offered it": in round 2 our offer is always on the slate. Its value is measured
on the model's own argmax picks that coincided with OUR round-1 lane-A offer for that row while rivals did not offer
the item (n = 946 at T=4, 2,011 at T=3): those are exactly scored added items. Predicted p 0.685 vs actual 0.624 (T=4),
0.677 vs 0.631 (T=3) -> off-slate value = c x p with c = 0.91-0.93 (0.84-0.87 at T=2). Over all lane-A-added past-click
items (not argmax), p 0.282 vs 0.262 (T=4), quintiles 0.04/0.05, 0.10/0.10, 0.20/0.18, 0.36/0.33, 0.71/0.65 - the
model is calibrated on added items (calib.py, calib2.py). The same c is applied to the shipped rule's own off-slate picks.

### Robustness to rivals copying "most clicked" in round 2 (robust.py; model-valued, not label-checked)
If every rival also offered our shipped item A: model policy value 60.5 vs shipped 57.0 at T=4 (vs 61.8 if rivals
stay as in round 1); deciding with pi=1 switches 15 % instead of 21 % and loses only 1 point if rivals do not copy.

## Shipping module
`bestresp.py`: `pick(feedback_events, catalog_validity, x_pred_rows, mode='model'|'rival'|'shipped', own_prev=None)`
-> {rowid: item}; warm rows only (no valid past click -> not returned; keep lane A). numpy + pandas only.
`python bestresp.py <data_dir> [mode]` also works. Validated end-to-end on the emulation (validate.py reproduces the
table: T=4 model dLB -5.72, h2h +20.7; rival +0.12).
Runtime on the real round-2 input (175k feedback events, 75k x_pred rows, laptop CPU, single thread): ~10 s total
(train 2 s). Round-2 warm rows 61,610; `model` switches away from shipped on 32.4 %, `rival` on 3.4 % (run_r2.py,
picks saved in r2_picks.pkl).
IMPORTANT: pass `own_prev` = {event_id: our round-1 offered item} (from our round-1 submission; at build time bake it as
a small file). Without it our own round-1 offers count as rival offers, the predicted slates are wrong and the
emulation is contaminated (it then switches only 11 %; dLB -2.5, h2h +15.9 at T=4).

## Scripts
core.py (features, clogit), emu.py (builds te_T*.pkl), score.py (grid: LB/h2h), calib.py, calib2.py (added-item
calibration), est.py (calibrated EST table), robust.py (rival-copy sensitivity), validate.py (module end-to-end),
run_r2.py (real round-2 runtime).
