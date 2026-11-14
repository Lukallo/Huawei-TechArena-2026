# Luffy r2: WARM CLEAR FAVOURITES (unique top valid click count >= 2). Verdict: NOTHING. The favourite is the best LB pick in every subset tested.

Frames: Robin's rows_T{2,3,4}.pkl warm rows (r3 picks reproduced there); clear-favourite rows T=2 13,445 / T=3 9,719 / T=4 5,018
(errmap had 9,731 at T=3). r3 == favourite on 98.2 / 97.3 / 96.8 % of them (rest = rival switch). Select T=2, confirm T=3/T=4.
Scripts: feat.py (features from history < T only), dest.py, desc.py (desc.log), grid.py (grid.log, grid.csv), rules.py (rules.log, rules.csv).

## Where non-favourite clicks go (all cf rows; LB yardstick)
| T | fav | runner-up | other past click | shown, never clicked | never seen |
|---|---|---|---|---|---|
| 2 | 55.9 | 13.7 | 14.2 | 6.6 | 9.7 |
| 3 | 57.7 | 13.7 | 12.8 | 5.9 | 9.8 |
| 4 | 59.2 | 13.3 | 13.0 | 5.3 | 9.1 |
The ~42 % of misses are spread over 4 destinations and many items: no single alternative collects enough of them.

## Fragility is real but never flips the order (desc.log; P(click = fav) vs P(click = runner-up) vs P(click = most recent), T=3)
- margin c1-c2 = 1: 40.3 / 21.5 / 34.3; margin > 4: 81.9 / 4.5 / 77.6.
- ratio c2/c1 > 0.67: 40.1 / 32.7 / 38.8 (closest bin; T=2 44.7/27.8, T=4 41.4/28.8).
- clicks since last fav click >= 2: 39.1 / 20.6 / 14.3; fav skipped >= 3 since its last click: 38.1 / 26.2 / 21.2.
- fav share of clicks <= 0.3: 37.7 / 17.4 / 29.7; entropy > 1.5: 48.0 / 16.1 / 39.7; fav had 1 round-1 click: 43.1 / 14.7 / 39.6.
- fav global trend (last-day vs earlier win share, log < -0.5): 51.8 / 16.7 / 42.7 (no "abandoned item" effect).
- fav clicked only when it was the sole familiar item on the slate (solo=1): 74.1 / 2.6 — those favourites are SAFER, not weaker.
Every bin with n >= 40 on every split: fav > runner-up and fav > most recent.

## Selection search (grid.py): 18 binned features, all pairs x {runner-up, most recent} = 3,710 cells on T=2
- 141 cells with n >= 40 and gain > 0 on T=2; best genuine switch (alt != fav) +12 rows of 13,445 (+0.09 pt), not confirmed.
- Sum over all 141 T=2-positive cells: T=3 -257 rows, T=4 -741 rows (selection noise, then regression below 0).

## Hand rules (rules.py; paired dLB vs round-3 policy on all warm rows, user bootstrap 300; ctl = same switch on a random same-size cf subset, 20 draws)
| rule | T=2 dLB (SE) | T=3 | T=4 | rows changed T=3 | h2h T=3 |
|---|---|---|---|---|---|
| A ru: margin 1 & ru newer & fav skipped | -1.98 (0.24) | -1.43 (0.27) | -1.34 (0.30) | 1,058 | -1.8 (ctl -3.9) |
| B ru: c2/c1 > 0.67 & ru newer | -0.18 (0.07) | -0.02 (0.12) | -0.18 (0.17) | 218 | +5.0 |
| C mr: >= 2 clicks since fav & fav skipped >= 2 | -0.42 (0.12) | -1.51 (0.23) | -2.00 (0.28) | 655 | -11.6 |
| D mr: fav in last 5 <= 1 & mr in last 5 >= 2 | +0.01 (0.01) | +0.01 (0.03) | -0.35 (0.11) | 28 | -15 |
| E ru: c1 = 2 & share <= 0.3 & ru newer | -0.13 (0.10) | -0.12 (0.06) | -0.23 (0.07) | 102 | -7.1 |
| F ru: fav trend < -0.5 & margin 1 & ru newer | -0.35 (0.13) | -0.17 (0.10) | -0.25 (0.12) | 254 | +1.1 |
| G ru: solo-familiar fav & margin 1 | -1.77 (0.20) | -1.03 (0.16) | -0.73 (0.15) | 253 | -11.7 |
Closest to break-even is B (near-tie, runner-up more recent: T=3 sub-LB ru 38.9 vs fav 34.1, n=218) but it is negative on T=2 and
T=4; it is the "recent instead of most-clicked" family on near-ties (DEAD run 8 / Nami ties), new angle = margin, no gain.

## Why the favourite does not fail predictably
The thin-history gap (T=1 54.1 vs ceiling 58.9) is in-round taste the user has not revealed yet; when a clear favourite loses,
the click scatters (runner-up 13 %, other past clicks 13 %, unclicked items 15 %). Recency/skip signals that predict "fav is weaker"
lower P(fav) from ~60 to ~40 but lower P(any one alternative) too; none reaches P(fav). Nothing to change in venue/solution/bestresp.py.
Variants tried: 3,710 grid cells + 7 hand rules.
