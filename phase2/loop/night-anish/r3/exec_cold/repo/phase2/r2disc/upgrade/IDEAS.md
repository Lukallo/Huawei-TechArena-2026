# Two small upgrades to mode 4 (17:45 Dublin) -- verdict: DON'T SHIP either

Module: `bestresp.py` here = base (wt_r3/venue/solution/bestresp.py) + `pick(..., tie_decay=None, bag=0, bag_seed=0)`.
Defaults OFF: on the real round-2 input (own_prev.json) defaults give IDENTICAL picks to the base (0 of 61,610 warm rows differ,
same key set). Runtime on the laptop: base 11 s, tie_decay 13 s, bag=5 20 s, both 23 s.
Probe: `probe.py <T>` (uses ../bestresp te_T*.pkl, score.decide alpha 1, cand 'all', delta 0.10 = the published mode-4 numbers;
base LB 47.83 at T=4 reproduces IDEAS 47.8). Calibrated estimate = est.py method (on-slate exact, off-slate c*p, c from the
policy's own we-added picks). SEs = user bootstrap (300). h2h = rows where both picks on slate and differ.
Real-input changes: `run_r2.py` (log run_r2.log, picks r2_picks.pkl).

## A. tie_decay=0.95 in the shipped (default) rule; count stays primary, only the tie-break changes
| comparison | T | differ % | dLB all (SE) | dLB h0 / h1 | h2h n, d h0 / h1 | dEST all (SE) | dEST h0 / h1 |
|---|---|---|---|---|---|---|---|
| mode 2 level: shipped+td vs shipped | 4 | 3.3 | +0.26 (0.15) | +0.16 / +0.37 | 82 +1.2 / 36 +5.6 | -0.19 (0.16) | -0.30 / -0.08 |
| mode 2 level | 3 | 3.7 | +0.42 (0.17) | +0.35 / +0.50 | 140 +4.3 / 113 +8.9 | -0.15 (0.17) | -0.21 / -0.09 |
| **mode 4 + td vs mode 4** | 4 | 0.85 | +0.02 (0.08) | **-0.03** / +0.07 | 25 **-4.0** (20.5) / 6 +16.7 | -0.02 (0.08) | -0.08 / +0.03 |
| **mode 4 + td vs mode 4** | 3 | 1.15 | +0.21 (0.09) | +0.20 / +0.21 | 36 +11.1 / 25 +4.0 | +0.02 (0.07) | +0.05 / -0.01 |
Real round 2: changes 343 of 61,610 mode-4 picks (1,050 of the pure shipped picks).
Reading: the mode-2-level LB gain (+0.3..+0.4, consistent with teammates' +0.54) mostly disappears inside mode 4 because the
choice model already overrides most weak ties; calibrated estimate ~0 (the td winner more often is an item rivals do not offer).
**DON'T SHIP**: fails h0 at T=4 (dLB -0.03, h2h -4.0) and the calibrated estimate is not positive (+0.02 / -0.02, << 2 SE).

## B. bag=5: utility = mean of 5 clogit fits on user-bootstrap resamples (delta 0.10 kept)
| comparison | T | differ % | dLB all (SE) | dLB h0 / h1 | h2h n, d h0 / h1 | dEST all (SE) | dEST h0 / h1 |
|---|---|---|---|---|---|---|---|
| mode 4 bagged vs mode 4 | 4 | 1.15 | -0.08 (0.08) | -0.16 / 0.00 | 4 +25 / 7 +43 | +0.24 (0.07) | +0.18 / +0.31 |
| mode 4 bagged vs mode 4 | 3 | 1.71 | **-0.49 (0.11)** | -0.43 / -0.56 | 15 -13 / 41 **-17** | -0.03 (0.07) | 0.00 / -0.06 |
| A+B vs mode 4 | 4 | 2.07 | -0.12 (0.12) | -0.26 / +0.03 | 33 -6.1 / 12 +25 | +0.17 (0.11) | +0.03 / +0.31 |
| A+B vs mode 4 | 3 | 2.86 | -0.29 (0.14) | -0.23 / -0.35 | 51 +3.9 / 66 -9.1 | 0.00 (0.11) | +0.06 / -0.06 |
Real round 2: bag changes 757 picks, A+B 1,111. (Average-P variant not run: utility averaging already fails.)
**DON'T SHIP**: dLB negative at both T (significantly at T=3, -0.49 = 4.5 SE), h2h negative at T=3; the T=4 dEST +0.24 does
not replicate at T=3 (-0.03).
