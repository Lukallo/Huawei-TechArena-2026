# Optimising the ratio objective with a no-click outside option (ratio agent, 14 Nov ~17:35 Dublin)

Folder: C:/Users/luka/AppData/Local/Temp/claude/aa3ac8f2a158dced/87e5f0f1-1cd6-4ef3-a3bb-0348b1bbf8d5/scratchpad/r2disc/ratio/
Scripts: `emu_r.py` (build: choice model + click model, test table of ALL rows >= T), `score_r.py` (policies, ratio
score, bootstrap), `extra.py` (mode-4 delta scan under the ratio score, Dinkelbach lambda), `lift.py` (click-lift check).

## Verdict
The ratio-aware rule does NOT beat mode 4. No variant is >= 2 SE better on both user halves at both T=4 and T=3.
Keep mode 4 (delta 0.10) as it is. No drop-in module is delivered, because there is nothing to ship.

## What was built
1. Choice model: identical to mode 4 (conditional logit, 20 features, clicked pooled events before T).
2. Click model (new): logistic regression on ALL pooled events before T (60,014 at T=4, click rate 42.5 %).
   Inputs: I = ln(sum of e^v over the slate), Iu = ln(sum over the user's valid past clicks), ln(slate size),
   ln(1+hours since last click), never-clicked flag, user click rate (all events, pooled events), ln(1+hours since
   the previous row), ln(1+rows in the last 24 h), ln(1+hours since the state was frozen).
   Coefficient on I: 1.14 (T=4), 1.09 (T=3), 1.14 (T=2), so the data look like a plain logit with a no-click option.
   Log loss 0.587 vs 0.682 for a constant; deciles calibrated (0.10/0.09 ... 0.79/0.77).
3. Decision per row: offer o maximising Pc(o) x (p(o) - lambda), where p(o) is mode 4's win probability given a click
   and Pc(o) the click probability of the predicted slate with o on it. Same gate as mode 4 (switch away from the
   shipped pick only if the gain per unit of click probability is >= delta).
4. Optimal lambda (Dinkelbach iteration on the model's own N and D, no labels): 0.58-0.59 at T=4, 0.57-0.58 at T=3
   on warm rows; converges in 2-3 iterations.

## Emulated score (ratio over ALL test rows of warm users; 14,470 rows / 6,065 clicked at T=4, 28,729 / 12,121 at T=3)
Pick on the real slate: exact. Pick off the slate: clicked rows count 1 in the denominator and c x p in the numerator
(c = 0.91-0.94, measured as in est.py); a no-click row becomes a click with modelled probability g and then counts g
and g x c x p. SEs: user bootstrap (300).

| policy | T=4 S | vs mode 4 (SE), half 0 / half 1 | T=3 S | vs mode 4 (SE), half 0 / half 1 | T=2 vs mode 4 (SE) |
|---|---|---|---|---|---|
| shipped | 58.42 | -2.36 (0.37), -2.29 / -2.43 | 56.68 | -2.66 (0.29), -3.11 / -2.21 | -0.97 (0.26) |
| mode 4 (delta 0.10) | 60.78 | - | 59.34 | - | - |
| ratio, lambda* (0.58), delta 0.10 | 60.95 | +0.17 (0.11), +0.26 / +0.07 | 59.21 | -0.13 (0.09), -0.34 / +0.07 | |
| ratio, lambda 0.55, delta 0.10 | 60.69 | -0.10 (0.06), -0.21 / +0.02 | 59.40 | +0.06 (0.07), -0.03 / +0.15 | +0.04 (0.06) |
| ratio, lambda 0.45, delta 0.10 | 60.73 | -0.05 (0.07), -0.06 / -0.04 | 59.53 | +0.19 (0.07), +0.25 / +0.13 | +0.06 (0.07) |
| ratio, lambda 0.55, delta 0.05 | 60.43 | -0.35 (0.17), -0.17 / -0.54 | 59.22 | -0.13 (0.14), -0.05 / -0.21 | +0.44 (0.15) |
| ratio, lambda* , delta 0 | 60.61 | -0.18 (0.27), -0.36 / +0.01 | 58.85 | -0.49 (0.22), +0.02 / -1.00 | |
| ratio, lambda 0 (max clicks on us), delta 0 | 60.03 | -0.76 (0.30) | 58.46 | -0.88 (0.22) | -0.47 (0.22) |

Exact head-to-head vs mode 4 (both picks on the real slate, different items): never significant; e.g. lambda*,
delta 0.10: n=23, -17 (SE 19) at T=4; n=45, -4 (SE 13) at T=3; lambda 0.55 delta 0: n=230, -6.5 (6.2) / n=497, -3.2 (4.5).
Lower bound (clicked rows): all ratio variants within +-2 of mode 4's 47.9 / 46.9, mostly lower.

Split of the change vs mode 4 into (i) P(ours | click) and (ii) click-rate effect: both are within +-0.5 for every
variant (e.g. lambda 0.55 delta 0 at T=4: (i) -0.12, (ii) -0.11; lambda 0.8 delta 0: (i) +0.10, (ii) +0.11).

## Why there is nothing to gain
- With a coefficient of ~1.1 on I the world is close to a plain logit with an outside option. There the ratio rule
  ranks candidates by e^v x (S + (1-lambda) x e^v0) / (e^v0 + S + e^v), which orders them almost as mode 4's
  e^v / (S + e^v) does. The rule changes 2-15 % of mode 4's picks and the changed picks are worth the same.
- The click-rate effect is real but neutral for the ratio. Mode 4 picks an off-slate item on 35.5 % of rows (T=4);
  on their no-click rows the modelled chance to create a click is 0.24, which raises the number of clicked rows by
  14.7 % (shipped: 6.3 %). Those extra rows are won at c x p = 0.58, almost exactly the average score (0.61), so
  they move the ratio by under 0.1.
- The model's own ceiling is small: predicted S of the ratio rule minus predicted S of mode 4 is +0.95 with no
  gate and about 0 with the 0.10 gate (T=4).

## By-products worth keeping
- Under the ratio score mode 4 beats shipped by +2.36 (0.37) at T=4 and +2.66 (0.29) at T=3, both halves
  (2.29 / 2.43 and 3.11 / 2.21); at T=2 by +0.97 (0.26). This is 0.3-0.4 lower than the calibrated estimate without
  the click effect (2.81 / 2.99), because shipped's few added items draw extra clicks at a higher win share.
- Mode 4's delta 0.10 is still the best gate under the ratio score: delta 0 / 0.05 / 0.15 / 0.20 give -0.47 / -0.22 /
  -0.16 / -0.35 at T=4 and -0.52 / -0.26 / -0.77 / -0.85 at T=3.
- Click lift of an added item is predicted well out of sample (`lift.py`, rows >= T where our round-1 offer was a
  past click rivals rarely offered, n = 10,702 at T=4): actual click rate 0.440, model with our item 0.441, model
  with our item removed 0.342. By quartile of predicted lift (0.02 / 0.04 / 0.08 / 0.25) actual minus "removed"
  is 0.03 / 0.07 / 0.08 / 0.22. Not a causal test (no slate without our item is observed), but the size is consistent.
  Added never-clicked items lift the click rate by only ~1.5 points (0.357 actual vs 0.335 removed).

## Not done
- No drop-in bestresp.py with an objective parameter (no gain to ship; adding it would only add risk).
- Cold rows (no valid past click, lane A) are outside this harness; the click model could be reused there.
- Round-2 labels were not used (not available); everything is round 1, state frozen at T, at most 3 days ahead.
