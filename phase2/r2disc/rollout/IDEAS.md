# In-round rollout simulator - findings (14 Nov, ~17:45 Dublin)

Folder: C:/Users/luka/AppData/Local/Temp/claude/aa3ac8f2a158dced/87e5f0f1-1cd6-4ef3-a3bb-0348b1bbf8d5/scratchpad/r2disc/rollout/
Scope of every number: emulated round 2 (history = pre-round + round-1 events before day T, frozen; x_pred = ALL round-1
rows >= T in time order; scored on the clicked rows of users with >= 1 valid past click: 6,065 rows at T=4, 12,121 at
T=3, 18,241 at T=2). Mode 4 and mode 2 reproduced exactly (T=4: mode 2 on-slate 93.1 / LB 53.69; mode 4 on-slate 77.3 /
LB 47.96, head-to-head vs mode 2 +20.7 (SE 4.5), calibrated estimate +2.80 (0.36); T=3 +20.5 (4.0), +2.92 (0.33)).
SEs = user bootstrap (300). Halves = md5(user) % 2.

## Verdict (plain)
**The rollout does NOT beat mode 4. Not on head-to-head, not on the calibrated estimate, on neither half, at no T.
Keep mode 4.** No variant reaches +2 SE on anything; most are negative.
The reason is structural, not a tuning problem:
1. The fresh-state signals are valuable only because they reveal the user's REALISED in-round clicks. Even an oracle
   that is fed the real in-round clicks gains little top-1 over the frozen state: +0.0 / +1.1 / +2.4 points at a
   1 / 2 / 3-day horizon.
2. A simulation cannot recover those clicks. Rolling the state forward with sampled clicks is no better than frozen
   at 1-2 days and clearly WORSE at 3 days (-1.9 top-1, SE 0.2), and it gets worse with every further row.
3. The part that hurts is the exposure count ("shown again, not clicked"): simulated exposures alone cost -3.7 top-1
   at 3 days. That curve is a selection effect (users who do not click an item are users who do not like it), not a
   fatigue you can roll forward for a user whose clicks you cannot see. Simulated clicks alone are neutral (+/-0.1).

## 1. Policy results vs mode 4 (score.py; logs score_T*.log)
dEST4 = calibrated estimate, off-slate picks valued c x p with mode 4's own p (c = 0.92 past click / 0.80 never shown /
0.60 shown-never-clicked, as in switch/); this favours mode 4. dESTR = the same with the rollout model's p; this
favours the rollout. Head-to-head = both picks on the real slate and different (exact).

| policy (vs mode 4) | on-slate % T4/T3/T2 | LB T4/T3/T2 | h2h n, d (SE) T=4 | T=3 | T=2 | dEST4 (SE) T4/T3/T2 | dESTR T4/T3/T2 |
|---|---|---|---|---|---|---|---|
| mode 4 (reference) | 77.3 / 78.2 / 79.4 | 47.96 / 46.96 / 44.25 | - | - | - | - | - |
| rollout greedy (per-row argmax of MC-mean P(win)) | 71.0 / 73.9 / 72.2 | 44.6 / 44.7 / 40.9 | 185, -4.9 (6.7) | 462, -8.2 (4.7) | 687, +1.5 (3.8) | -1.21 (.30) / -0.75 (.22) / -0.73 (.21) | -0.16 / -0.07 / -0.04 |
| rollout greedy + guard delta 0.10 vs mode-2 item | 85.2 / 87.6 / 88.6 | 51.2 / 50.1 / 48.0 | 169, -12.4 (6.3) | 383, -19.8 (4.9) | 624, -6.2 (4.3) | -0.92 / -1.68 / -1.13 | -0.37 / -1.23 / -0.86 |
| rollout, best single item for all rows ("const") | 74.8 / 77.7 / 76.2 | 46.4 / 46.5 / 42.8 | 179, -2.2 (6.3) | 467, -11.3 (4.8) | 669, +3.3 (4.2) | -0.68 (.25) / -0.38 (.23) / -0.12 (.20) | -0.24 / -0.18 / +0.01 |
| rollout, better of greedy / const per user ("best") | 71.8 / 74.8 / 72.8 | 45.1 / 45.1 / 41.3 | 181, -1.1 (6.8) | 465, -9.0 (4.4) | 678, +2.5 (4.0) | -1.07 / -0.70 / -0.61 | -0.07 / -0.08 / +0.03 |
| rollout greedy, objective P(win given click) | 80.1 / 82.5 / 82.9 | 48.1 / 46.9 / 44.5 | 375, -9.9 (4.2) | 916, -17.6 (3.3) | 1476, -9.9 (3.0) | -1.51 / -2.23 / -1.60 | -0.71 / -1.56 / -0.96 |
| same model, NO state update ("frozen" best response) | 68.1 / 69.0 / 67.9 | 43.6 / 42.5 / 39.3 | 181, +8.3 (6.8) | 426, -0.2 (4.3) | 716, +4.7 (4.0) | -0.85 (.33) / -0.74 (.25) / -0.16 (.26) | -0.42 / -0.55 / -0.04 |
| frozen + guard delta 0.10 | 82.4 / 82.9 / 83.7 | 50.2 / 48.7 / 46.1 | 150, -1.3 (7.0) | 312, -13.5 (5.4) | 478, -4.4 (5.3) | -0.54 / -0.79 / -0.33 | -0.11 / -0.48 / -0.19 |

Halves (h0 / h1), the two least-bad rollout policies:
- greedy, h2h vs mode 4: T=4 -14.8 (9.4) / +4.1 (8.3); T=3 -4.5 (5.9) / -11.6 (6.0); T=2 +2.0 (5.4) / +0.9 (5.3).
  dEST4: -0.99 / -1.43; -0.44 / -1.06; -0.60 / -0.87.
- const, h2h vs mode 4: T=4 -11.5 (8.4) / +6.5 (10.2); T=3 -10.9 (5.7) / -11.7 (6.9); T=2 +5.9 (6.0) / +0.3 (6.4).
  dEST4: -0.95 / -0.42; -0.42 / -0.33; +0.15 / -0.39.
Gate "beats mode 4 by >= 2 SE on head-to-head AND calibrated estimate on both halves": failed by every policy.

Rollout vs the same model without rollout (isolates the simulation; exact head-to-head, rollout greedy minus frozen):
T=4 -14.6 (8.3), T=3 -12.2 (5.9), T=2 -3.1 (5.0). The simulation does not help the policy either.
(All policies still beat mode 2 on head-to-head, e.g. greedy +13 at T=4 - that is the choice model, not the rollout.)

## 2. Why: prediction on the real test slates (replay.py; logs replayR*.log)
Same fresh model, real pooled slates of the test rows, top-1 = argmax P(item | click) equals the clicked item.
State variants: frozen at T / rolled out with sampled clicks (N=32) / clicks only (no exposure counting) /
exposures only (no clicks) / ORACLE (the real in-round slates and clicks fed back - unknowable at predict time).

| state | top-1 T=4 (1-day horizon) | T=3 (2 days) | T=2 (3 days) | LL T=4 / T=3 / T=2 |
|---|---|---|---|---|
| frozen | 57.71 | 55.26 | 51.84 | -1.1451 / -1.2003 / -1.2631 |
| rollout (sampled clicks + exposures) | 57.79 | 55.21 | 49.93 | -1.1497 / -1.2135 / -1.3033 |
| rollout, clicks only | 57.59 | 55.41 | 51.72 | -1.1446 / -1.1980 / -1.2677 |
| exposures only | 57.69 | 54.41 | 48.17 | -1.1605 / -1.2356 / -1.3289 |
| oracle fresh state | 57.71 | 56.36 | 54.28 | -1.1343 / -1.1751 / -1.2118 |
| rollout - frozen (SE) | +0.08 (0.18) | -0.05 (0.18) | -1.91 (0.21) | -0.005 / -0.013 / -0.040 (SE 0.001) |
| oracle - frozen (SE) | +0.00 (0.33) | +1.10 (0.29) | +2.44 (0.33) | +0.011 / +0.025 / +0.051 (SE 0.003) |

By row index at T=2 (rows 0..8): frozen 50.8 51.2 51.0 52.4 52.1 50.8 54.1 51.9 52.4; rollout 50.8 51.2 50.3 51.2 50.4
48.2 51.6 47.0 48.2; oracle 50.8 53.1 52.4 55.2 54.5 55.5 55.7 56.1 55.3. The oracle's gain is flat at about +3 from row 3
on; the rollout drifts further below frozen with every row. Round 2 has 15 rows over 5 days, so the drift would be larger.
The only thing the rollout improves is P(any click) (log-loss 0.582 vs 0.599 at T=4, 0.624 vs 0.652 at T=2): frozen state
over-predicts clicks (0.46-0.48 vs 0.42 actual). That does not enter the score.
For reference, mode 4's own top-1 on these slates (model2/IDEAS.md): 58.13 / 56.14 / 52.83 - still above this model
frozen, so the fresh model is not a better choice model either.

## 3. Timestamp-only features (known at predict time) tried on the frozen state (replay.py <T> 8 age|gap|lag|lag0 none,real)
Run on the 21-feature model before the rival-frequency features were added (its frozen top-1: 57.72 / 54.81 / 51.41).
- Hours since the user's previous row (x clicked / top / last / never): hurts on frozen state, 55.55 / 52.07 / 47.01.
- Item age since valid_from: 58.10 / 55.99 / 53.03, i.e. +0.4 / +1.2 / +1.6. NOT trustworthy: the catalogue is per round
  (95 % of items have valid_from within 1.3 days of the round start, 5-day validity), so item age is the day of the
  round; inside the T-split the training days and test days do not overlap, the coefficient of "age < 72 h" flips from
  -0.02 to -1.5 between T, and predicted P(click) explodes to 0.66-0.74 (actual 0.42). It is a day-of-round trend
  extrapolated, not an item effect. It can only be tested properly once a second labelled round exists (train on
  round 1 by day-of-round, test on round 2).
- Lag-matched training (state snapshots at every day boundary, each later event of the window as a training row with
  the snapshot state, with and without lag interactions): 56.92-57.25 / 55.04-55.17 / 51.12-51.94; LL +0.004..+0.013
  better than fresh-trained, top-1 within +/-0.8. Nothing robust. With round-2 labels this becomes an exact
  deployment-condition training set (state frozen at round start, 5 days of labelled rows) - the one thing here worth
  re-running for round 4, not for round 3 unless round-2 labels arrive in time.

## 4. What was built
`rollout.py` (numpy + pandas only):
- Fresh choice model: conditional logit with a no-click alternative, one softmax per pooled event (clicked or not),
  state as of the event's exact time. 25 item features: ln(1+clicks), clicks/max, is-top, is-last-click, ln(1+exposures
  since the item's last click) + two bins, ln(1+exposures) for never-clicked, shown-never-clicked, never-shown,
  ln(1+hours since the item's last click), ln(1+hours since the user's last click) x last / x clicked, item win-share and
  first-exposure logits (leave-one-out), ln(1+global shows), click share, ln(1+non-clicks), interactions, rival
  frequency, ln(1+losses), smoothed user-item CTR. 8 no-click features (hours since the user's last click, pooled click
  rate, slate size, number of past-clicked items on the slate, ...). Fit 4 s on round 1 (75,000 pooled events).
- `Sim`: vectorised state for all users x N Monte-Carlo copies x item universe (past clicks + every item on the user's
  pooled slates + 3 hit + 3 most-shown items, <= 32). Rival slate of a row = one of the user's earlier pooled slates
  drawn at random (our own earlier offer removed; items outside the universe count as generic never-seen items);
  users without pooled history get 3.7 generic items. `run()` = policy rollout, `replay()` = diagnostics on given slates.
- Policies: `greedy`, `const`, `best`, optional `delta` guard versus the mode-2 item, `update=False` = frozen.
- `pick(feedback_events, catalog_validity, x_pred_rows, own_prev=None, policy_name='greedy', delta=0.0, N=32)`
  -> {rowid: item}, warm rows only, same conventions as bestresp.pick.
Runtime on the real round-2 input (175k events, 75k rows, laptop): 16.5 s total (fit 4.1, build 0.4, rollout 11.7;
N=32, 4,184 warm users x 15 rows x 26 items); `const` / `best` cost 5 rollouts (~60 s). 61,610 warm rows; greedy differs
from mode 4 on 23.9 % and from mode 2 on 39.8 % of them.

## Scripts
rollout.py (model, simulator, policies, pick), emu.py (emulation, writes picks_T*.pkl), score.py (on-slate / LB / h2h /
calibrated estimates / halves), replay.py (frozen vs rollout vs oracle on real slates; optional feature modes),
run_r2.py (runtime on round 2), mode4.py (copy of bestresp.py that also exposes its candidate table).
Logs: score_T{4,3,2}.0.log, replayR{4,3,2}.0.log (final model), replay{4,3,2}.0.log and replay_{age,gap,lag,lag0}*.log
(21-feature model), v1logs/ (first run, 21-feature model: same conclusions).

## Not checked
- Rival slates are resampled from the user's earlier pooled slates; rivals that change strategy in round 2 are not
  modelled (same assumption as mode 4).
- The oracle and replay numbers use the real slates, which contain our own round-1 lane-A offer.
- N was not varied beyond 8 / 32; the comparisons use Rao-Blackwellised probabilities, so MC noise is not the limit.
