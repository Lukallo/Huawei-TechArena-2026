# Rivals adapt in round 2 - does mode 4 need a scenario hedge? (14 Nov, wave 2)

Folder: C:/Users/luka/AppData/Local/Temp/claude/aa3ac8f2a158dced/87e5f0f1-1cd6-4ef3-a3bb-0348b1bbf8d5/scratchpad/r2disc/rivals/

## Verdict (plain)
**Nothing beats current mode 4 robustly. Keep mode 4 unchanged (q = 0, delta = 0.10).**
- Mode 4 is already scenario-robust: in the simulator it beats mode 2 in every one of six rival scenarios
  (+1.8 to +4.5 points at T=4, +1.7 to +3.9 at T=3), including "every rival adds the user's most-clicked item".
- The hedge (assume rivals offer the most-recent / most-clicked item with probability q) moves the expected score by
  -0.2 .. +0.15 points, and on the round-1 replay it is slightly WORSE than mode 4 at T=3 (dEST -0.3 to -0.6, 2-3 SE).
- Mode 2 is the fragile one, not mode 4: its simulated score ranges 56.4-63.4 across scenarios, mode 4's 60.9-65.2.

Scope of every number: emulated round 2 (history = pre-round + round-1 events before day T; test = clicked round-1
rows >= T of users with >= 1 valid past click: 6,065 rows at T=4, 12,121 at T=3). Scenario scores are MODEL-SIMULATED
(not label-checked); replay numbers are exact where the pick is on the real slate.

## Simulator and its calibration (sim.py, cal.py)
Simulator = the mode-4 conditional logit utilities v; P(item wins) = softmax over (rival slate + our pick); items the
user never saw get utility 0.4 x e_new. The 0.4 (and temperature 1.0) were fitted on real round-1 slates, user half 0,
and are also the best grid point on half 1 and at T=3 (with the module's own e_new the simulator gives never-seen items
14 % of clicks; actual 6.7 %).
Calibration on real slates, simulated vs actual win rate (T=4 / T=3):
most-clicked 0.566 vs 0.577 / 0.556 vs 0.557; most-recent 0.539 vs 0.536 / 0.524 vs 0.534; never-clicked 0.054 vs 0.050 /
0.053 vs 0.053; our own added past clicks 0.275 vs 0.262 / 0.281 vs 0.270 (5 % optimistic on added items).
Most-clicked by number of past clicks on the slate (1..5), T=4: 0.75/0.62/0.54/0.46/0.37 simulated vs
0.75/0.64/0.57/0.45/0.37 actual.
Known bias: decisions and valuation share the same utilities, so the simulator flatters model picks. In the unchanged
scenario it says mode 4 - mode 2 = +3.8 (T=4) where the calibrated replay estimate is +2.9. Read scenario gaps as
about 1 point optimistic for mode 4 vs mode 2; comparisons among mode-4 variants are less affected.

## Scenarios
Rival slate = real round-1 slate of the row minus our own unique offer, then modified. "vanish" = share of rivals'
never-clicked-by-this-user items that disappear because their teams switched (assumed, not measured: we cannot see
per-team offers).
| | scenario | prior weight |
|---|---|---|
| S0 | unchanged round-1 behaviour | 0.20 |
| S1 | most-recent past click always offered, everything else stays | 0.20 |
| S2 | most-recent always + 2nd-most-recent 50 %, 50 % of other items vanish | 0.15 |
| S3 | most-clicked always offered, 25 % vanish | 0.15 |
| S4 | most-recent + most-clicked always, 2nd-most-clicked 50 %, 50 % vanish | 0.20 |
| S5 | most-recent + most-clicked + 2nd-most-clicked always, 75 % vanish | 0.10 |
The prior weights are my judgment, not data.

## Simulated score per scenario (T=4; T=3 EXP in the last column)
| policy | S0 | S1 | S2 | S3 | S4 | S5 | EXP | dEXP vs mode 4 (SE; halves) | T=3 dEXP vs mode 4 (SE; halves) |
|---|---|---|---|---|---|---|---|---|---|
| mode 2 (most-clicked) | 60.65 | 57.58 | 58.85 | 63.40 | 58.87 | 56.40 | 59.40 | -3.48 (0.17; -3.57/-3.38) | -3.08 (0.14; -3.28/-2.88) |
| **mode 4 current** | 64.47 | 61.21 | 62.70 | 65.24 | 62.32 | 60.85 | 62.88 | - | - |
| hedge q=0.25 (rec, mc; 2nd 0.12) | 64.06 | 61.35 | 62.85 | 65.34 | 62.53 | 60.96 | 62.91 | +0.04 (0.03; -0.01/+0.08) | -0.04 (0.03; -0.09/+0.02) |
| hedge q=0.5 | 63.65 | 61.33 | 62.87 | 65.17 | 62.66 | 61.10 | 62.84 | -0.03 (0.05; -0.13/+0.07) | -0.05 (0.03) |
| hedge q=1 | 63.25 | 61.22 | 62.88 | 64.87 | 62.70 | 61.28 | 62.72 | -0.15 (0.05) | -0.23 (0.05) |
| hedge q_rec=0.5 only | 63.92 | 61.83 | 63.17 | 65.02 | 62.62 | 60.94 | 63.00 | +0.12 (0.04; +0.04/+0.20) | +0.04 (0.03; +0.02/+0.06) |
| hedge q_mc=0.5 only | 63.68 | 60.83 | 62.31 | 65.44 | 62.17 | 60.50 | 62.55 | -0.33 (0.05) | -0.22 (0.03) |
| q_rec=0.5, delta 0.05 | 64.06 | 61.98 | 63.31 | 64.75 | 62.66 | 61.16 | 63.07 | +0.19 (0.04; +0.10/+0.28) | +0.15 (0.03; +0.13/+0.17) |
| scenario mixture A (0.4/0.2/0.2/0.2) | 63.83 | 61.42 | 62.90 | 65.30 | 62.59 | 60.95 | 62.89 | +0.02 (0.04) | -0.06 (0.03) |
| scenario mixture C (0.1/0.3/0.2/0.4) | 63.51 | 61.38 | 62.92 | 65.14 | 62.66 | 61.04 | 62.82 | -0.05 (0.05) | -0.11 (0.04) |
| mode 4, only switch to higher-utility items | 64.36 | 61.17 | 62.69 | 65.26 | 62.33 | 60.87 | 62.85 | -0.02 (0.01) | -0.01 (0.01) |
| mode 4, delta 0.20 | 63.43 | 60.42 | 61.82 | 65.28 | 61.67 | 59.74 | 62.14 | -0.73 (0.07) | -0.79 (0.06) |
Reading: the only hedge with a positive expected gain is q_rec = 0.5 (most-recent item assumed offered with
probability >= 0.5). It gains +0.5 to +0.6 in S1/S2, loses 0.4-0.55 in S0 and 0.2 in S3; it pays only if
P(rivals newly add the most-recent click) is above roughly one half. Hedging on most-clicked hurts in every scenario
except S3. Why mode 4 is robust: almost all of its switches go to items the model values at least as much as the
most-clicked item (the "higher-utility only" variant differs on 0.4 % of rows), so they stay good when rivals add it.

## Round-1 replay check (replay.py; exact where on the real slate; EST as in bestresp/est.py, cfac 0.92 / 0.93)
| policy | T | on-slate % | on-slate score | LB | dEST vs mode 2 (SE; halves) | h2h vs mode 2 | dLB vs mode 4 (SE) | dEST vs mode 4 (SE; halves) | h2h vs mode 4 |
|---|---|---|---|---|---|---|---|---|---|
| mode 2 | 4 | 93.1 | 57.7 | 53.7 | - | - | +5.84 (0.49) | -2.91 (0.38) | n=290 -20.7 (4.9) |
| mode 4 current | 4 | 77.0 | 62.2 | 47.9 | +2.91 (0.37; +2.82/+3.00) | n=290 +20.7 (5.2) | - | - | - |
| q_rec=0.5 | 4 | 77.3 | 62.1 | 48.0 | +2.70 (0.38; +2.91/+2.48) | n=245 +24.9 (5.4) | +0.10 (0.22) | -0.21 (0.17; +0.09/-0.52) | n=52 +11.5 (12.2) |
| q_rec=0.5, delta 0.05 | 4 | 73.4 | 62.9 | 46.2 | +2.72 (0.46; +2.94/+2.49) | n=327 +19.6 (4.7) | -1.65 (0.30) | -0.19 (0.23; +0.12/-0.52) | n=88 +10.2 (11.0) |
| q=0.25 | 4 | 78.2 | 62.3 | 48.7 | +3.01 (0.36; +3.12/+2.90) | n=242 +29.3 (5.1) | +0.82 (0.19) | +0.10 (0.15; +0.30/-0.10) | n=52 +17.3 (11.5) |
| mode 4 current | 3 | 77.9 | 60.1 | 46.9 | +3.05 (0.31; +3.47/+2.64) | n=625 +20.6 (3.9) | - | - | - |
| q_rec=0.5 | 3 | 78.4 | 59.9 | 47.0 | +2.78 (0.31; +3.38/+2.18) | n=494 +25.7 (4.6) | +0.09 (0.18) | -0.27 (0.12; -0.09/-0.45) | n=136 -3.7 (8.2) |
| q_rec=0.5, delta 0.05 | 3 | 75.1 | 60.9 | 45.7 | +3.02 (0.33; +3.52/+2.52) | n=664 +21.5 (3.5) | -1.16 (0.23) | -0.04 (0.15; +0.05/-0.12) | n=216 +5.1 (5.8) |
| q=0.25 | 3 | 79.0 | 59.7 | 47.2 | +2.72 (0.30; +3.04/+2.40) | n=473 +25.2 (4.7) | +0.31 (0.17) | -0.33 (0.13; -0.42/-0.24) | n=154 -7.1 (8.2) |
No hedge beats mode 4 on the replay; q=0.25 is positive at T=4 and negative at T=3. Full table for all 18 policies:
run `python replay.py 4.0 3.0`.

## Fatigue / exposure hint (lead update 17:00) - fatigue.py
State frozen at round-1 start, as it will be in round 2. The pre-round favourite's on-slate win rate does NOT fall
over the user's rows: 0.32 on the 1st row, 0.36-0.37 on rows 2-8, 0.39 on rows 9-11, 0.43 on rows 12-15; within-user
slope +0.4 points per row. By in-round exposures: 0.32 at 0, 0.37 at 3-7, 0.41 at 8+. So no case for rotating to a
different item on later rows. What does separate users is in-round behaviour we cannot see when predicting: after
>= 3 in-round exposures, 0.18 if never clicked in-round vs 0.52 if clicked; last in-round click was this item 0.62,
another item 0.25. That is information for round 3 (it will be in the feedback), not for round 2.

## Deliverable
`bestresp.py` in this folder: drop-in, same `pick()` signature plus two optional keywords `q_rec=0.0, q_mc=0.0`.
With the defaults it returns exactly the current mode-4 picks (check.py: identical on all 6,065 T=4 rows; 2.1 s).
`q_rec=0.5` changes 5.2 % of rows. Recommendation: do not swap it in; it is only there if the team's belief is
that most rivals will newly add the most-recent click (then `q_rec=0.5`, expected +0.5 in that case, -0.5 otherwise).

## Not done / caveats
- Scenario values are simulated, never label-checked; the vanish shares and prior weights are assumptions.
- The simulator's 0.4 factor for never-seen items was not carried into the decision rule: tried ("mode4 kap=.4"),
  dEXP -0.06 / -0.08, replay dEST -0.12 / -0.40. Not better.
- T=2 not run. Cold rows (no valid past click) untouched.

## Scripts
sim.py (scenarios, policies, simulator; writes picks_T*.pkl), cal.py (simulator calibration), replay.py (round-1
replay metrics), fatigue.py (exposure probe), check.py (module equivalence), bestresp.py (drop-in).
