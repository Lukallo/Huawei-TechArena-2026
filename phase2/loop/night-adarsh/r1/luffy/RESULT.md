# Luffy r1: STALENESS. Verdict: no bomb, no lever. What a frozen policy loses to staleness is missing information, and nothing in the row's own timestamp makes up for it.

Frames: T=1 (test days 1-4, 0-3 d stale, 24,455 warm rows), T=2 (18,241). Base = round-3 policy (r3), reproduced exactly
(own argmax reproduces r3t on 100% of rows; rows where r3's rival switch fired are kept as r3 in every variant).
Metric = Robin's LB/dLB with user bootstrap 300 (lib.py evalp). Scripts: build.py, lib.py, diag.py, diag2.py, diag3.py, exp1.py, exp2.py; logs *.log, exp1.csv.

## The number that says it is information, not something a day-aware policy can see coming (matrix.log; r3 LB, warm rows, by absolute round-1 day)
| history ends | day1 | day2 | day3 | day4 |
|---|---|---|---|---|
| T=1 | 48.58 | 47.50 | 45.22 | 47.13 |
| T=2 |  | 49.92 | 49.07 | 50.86 |
| T=3 |  |  | 52.09 | 52.79 |
| T=4 |  |  |  | 54.00 |
- Down a column (same rows, fresher history): +3.7 / +1.9 / +1.2 per extra day of in-round clicks. That is the whole staleness loss.
- Along a row (same history, later row date): flat and non-monotone (-1.4 from day 1 to day 4 at T=1, +0.9 at T=2), and no
  row-date feature changes the best pick (below). The loss comes from the in-round clicks we don't have. Every team is equally blind to them.
- Fresh-state oracle (DEAD: +0.0/+1.1/+2.4 at 1/2/3 d) bounds every in-round-state idea under the +2 bar anyway.

## What a day-aware policy could change, tested (about 40 variants)
1. New items: 521 items arrive mid-round, and NO team offered any of them in round 1 (0 slates, 0 clicks on any day). Untestable on round 1; a pure bet.
2. Drift old favourite -> newer clicks: where the most recent click L differs from the default pick P, P wins at every
   stale day (T=1 43/44/36/37 vs L 26/22/25/24; T=2 45/42/43 vs 17/19/18). The 2nd-ranked item never closes the gap. No crossing, so no day switch.
3. In-round reinforcement toward consensus (the past click rivals offer most, F): at T=1 the gap closes (P 44.6 -> 35.3 vs F 23.3 -> 25.7)
   but never crosses, and at T=2 it is flat. No day-dependent rival threshold helps.
4. Day-aware kernels (power law in row time minus click time, which re-ranks with row time, unlike exponential/tie_decay, which cannot):
   best T=1 +0.04 (0.07), T=2 -0.09; d>=1 is negative (-0.3 to -1.6, z up to -7). The shuffled-ts control gives the same numbers. Differ < 1-3% of rows.
5. Time-aware conditional logit over past clicks (s x {count, top, recency, first-click age, item age, time to expiry, f_pool, p}):
   fit T=2 -> test T=1 +0.58 (0.22), but no-s +0.38 (0.25) and shuffled-ts +0.36 (0.23), so the day part is +0.2 (noise);
   fit T=1 -> test T=2 +0.03 (0.26) vs shuffled +0.15. Its on-slate share rises to 97-99% with h2h -8 to -16: the known rival-offer LB artefact.
6. Rivals by day: slates grow 4.07 -> 5.24 items and the click rate falls 44.9 -> 40.6% from day 0 to day 4. This hits everyone; it does not change which item is best.

## Rows changed: <= 3% (kernels), 9-13% (logit, artefact). Venue: nothing to ship. If anything, the evaluation note is the takeaway:
T=3/T=4 splits flatter absolute levels by about 2-4 points for a real 5-day round, but paired dLB between policies is not row-date dependent in any test here.
