# Pick among past clicks - findings (emulated round 2; history < day T of round 1, test = clicked round-1 rows >= T)

Scope of every number: WARM clicked rows only (>= 1 valid past-clicked item): 6,065 rows at T=4, 12,121 at T=3,
18,241 at T=2. "Shipped" = most-clicked valid past item, tie -> most recent. LB = off-slate pick counted as a loss.
Scripts (all in this folder): prep.py (candidate tables c_T*.pkl), lib.py, ceil.py, uni.py, rules.py, decomp.py,
ne.py, ours.py, final.py.

## Verdict
No rule that chooses differently among past clicks beats the shipped rule on the lower bound by a transferable
margin. Nothing here clears +2. Recommendation: keep the shipped rule. The 29 points of headroom exist but are not
reachable from click-history features; the only open upside is an unverifiable off-slate bet (idea 2).

## (a) Ceiling (ceil.py)
| T | winner is a valid past click (perfect chooser) | shipped LB | shipped top-1 accuracy when a past click wins |
|---|---|---|---|
| 2 | 81.4 | 49.3 | 60.6 |
| 3 | 82.0 | 51.7 | 63.0 |
| 4 | 83.2 | 53.7 | 64.5 |
- Winner's rank under the shipped order (T=4): 1st 64.5 %, 2nd 18.4 %, 3rd 7.4 %, 4th 4.3 %, 5th+ 5.5 %.
- When shipped loses (46 % of rows): 15 % pick was off-slate, 64 % another past click won, 36 % a non-past item won.
- The loss is concentrated where the top count does not stand out: margin (top count - 2nd count) 0 -> shipped 27.5 %
  vs ceiling 74 %; margin 1 -> 39 % vs 78 %; margin >= 4 -> 77 % vs 91 % (T=4).

## Structural fact that explains most results (uni.py, ours.py)
Rival offers were almost fixed per user in round 1: a past-clicked item that was on > 75 % of the user's round-1
slates before T is on the test slate 100 % of the time; one on < 25 % is on it 4-15 % of the time. So in emulation
"on-slate" is nearly a known attribute, and any rule can buy lower-bound points by preferring such items. That is a
round-1 rival behaviour, not a user preference, and rivals will change in round 2.

## Ranked ideas

### 1. Keep shipped; do NOT add tie-breaks or bonuses (tested, all within noise or negative) - rules.py
dLB vs shipped (SE), test T=4 / test T=2:
- most clicks among last 5 clicks, then count: -0.35 (0.24) / +0.61 (0.17)
- count + last-5 count: +0.02 (0.20) / +0.65 (0.16)   <- sign not stable across splits
- count + streak length of the current run: -1.68 (0.30) / -2.15 (0.27)
- count + 0.5 x clicks at the same time of day (+-3 h): +0.45 (0.23) / -0.62 (0.18)
- round-1 clicks first, then count: 0.00 (0.16) / +0.19 (0.11)
- tie -> item's global round-1 win share: -0.23 (0.32) / -1.79 (0.31)
- count - 0.15 x losses, or tie -> fewest losses: -0.61 (0.20) / -0.69 (0.16)

### 2. Tiny logistic scorer with a switch margin (uncertain, small) - final.py, ne.py
Rule: for every valid past-clicked item compute
  z = -2.007 + 0.971 ln(1+n) + 1.002 n/N + 0.142 c5 + 0.008 streak - 0.631 ln(1+L) + 0.363 n/nmax,  p = sigmoid(z)
  n = user's clicks on the item, N = user's total clicks, c5 = clicks on it among the user's last 5 clicks,
  streak = length of current run if it is the last-clicked item else 0, L = times it was on a clicked slate of this
  user and lost, nmax = max n over the user's valid past clicks. (Coefficients: pooled fit on on-slate candidates.)
  Offer the argmax-p item only if p exceeds the shipped pick's p by >= 0.10; otherwise the shipped pick.
Numbers (cross-half and cross-T fit), margin 0.10:
| train->test | switched rows | on-slate | on-slate score | dLB (SE) | both on slate & differ: new vs shipped (n) | dEST (SE) |
|---|---|---|---|---|---|---|
| 3->4 | 3.0 % | 90.4 | 58.6 | -0.73 (0.15) | 58.8 vs 0.0 (17) | +0.46 (0.12) |
| 2->4 | 2.8 % | 90.7 | 58.5 | -0.68 (0.14) | 55.6 vs 5.6 (18) | +0.32 (0.11) |
| 4->3 | 5.1 % | 88.4 | 56.9 | -1.41 (0.20) | 58.3 vs 16.7 (72) | +0.72 (0.15) |
| 4->2 | 3.8 % | 89.3 | 54.0 | -1.03 (0.15) | 45.1 vs 19.8 (91) | +0.52 (0.11) |
(shipped: on-slate 93.1 / 92.7 / 92.6, on-slate score 57.7 / 55.7 / 53.3 at T=4 / 3 / 2.)
dEST models the off-slate outcome as the scorer's own p. Support for that: on past-click candidates that rivals did
NOT usually offer but which were on the test slate, p is calibrated (pred 0.30 -> actual 0.30, 0.48 -> 0.53,
0.66 -> 0.82, n = 2,795 at T=3). Against it: those rows are chosen by a rival, not random; on the 35-47 candidates
per split that WE brought, actual vs predicted is 0.20 vs 0.28, 0.35 vs 0.36, 0.28 vs 0.30 (too few to decide).
With off-slate p discounted by 0.75 the gain is +0.07..+0.19 (SE 0.11-0.13), i.e. zero. Shipped wins 34-39 % on the
rows where the scorer goes off-slate, so the switch needs > ~37 % there to pay.
Expected value: about +0.3..+0.7 on warm rows if the off-slate model holds, -0.7..-1.4 if off-slate picks lose.

### 3. Larger logistic (21 history features) - same bet, bigger and less stable - rules.py, decomp.py
dLB -3.8 (T2->T4), -5.4 (T3->T4), -8.4 (T4->T2); on-slate 70-82 %; on-slate score 58-62. When both picks are on the
slate and differ it wins 45 vs 25-28 (n ~ 200) at T=4, 38 vs 32 (n = 994) at T=2. Modelled gain +0.7..+5.5 depending
on the off-slate assumption, but its probabilities are not stable across splits (train T=4 -> test T=2 over-predicts
non-usual candidates: 0.46 predicted vs 0.32 actual). Not shippable today.

### 4. "Most-clicked among items rivals always offered" - lower-bound gain that is likely an artefact - rules.py
Rule: restrict to past clicks that were on > 75 % of the user's round-1 slates, if any; then most-clicked.
dLB +0.91 (0.28) at T=4, +1.51 (0.21) at T=2, both user halves positive; on-slate 99.3 %.
But where both picks are on the slate and differ, it loses badly: 7.1 vs 70.7 (n = 99), 12.4 vs 63.8 (n = 340). The
whole gain is rows where the shipped pick is off-slate and scored as a loss; in the real game that pick is added to
the slate and, being the user's top item, probably wins often. Also depends on rivals repeating round-1 offers.
The same holds for "logistic x usual-on-slate" variants (+0.5..+1.5 LB, same-slate comparison 25 vs 41). Do not ship.

## Item-level and user-level signals (b, c, d) - what the tables say (uni.py, T=3, on-slate candidates)
- Losses matter at fixed click count: 2 clicks & 0 losses wins 56 %, 2 clicks & 5-8 losses 16 %. But low-loss items
  are the rarely-shown ones, so they are mostly off-slate: unusable under the lower bound.
- Share of the user's clicks: 3 clicks at share <= 0.2 -> 28 %, at share > 0.75 -> 67 %.
- Last-5 window: 3 clicks with 0 in the last five -> 9 %, 3 of the last five -> 52 %; already mostly implied by count.
- Global item win share only separates the top bin (> 0.5: +10..20 points at equal count); item popularity: nothing.
- Round-1 vs pre-round clicks, days into the test window: no effect at fixed count.
