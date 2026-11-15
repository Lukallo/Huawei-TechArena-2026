# Fresh-eyes ideas for warm rows (r2/fresh)

All numbers: round-2 days 1-3 only (18,521 warm clicked rows, 3,990 users), vs the current rule (missdecay),
scorer `score_warm.score`. dLB counts an off-slate pick as a loss. Nothing cleared +2.0 at 3 SE, so days 4-5
were not opened. Scripts: `diag.py`, `diag2.py`, `tests.py`, `tests2.py` (this folder). About 30 variants were
scored on the same days, so the best z of ~2.5 is not evidence on its own.

## What the data looks like (diag.py, diag2.py; labels used for description only)
- The current pick is on the realised slate 99.7 % of the time; the slate on clicked rows has 3.1 items, of
  which 2.3 are the user's own valid past clicks. Rivals already offer the user's past clicks.
- Winner is the current pick 50.8 %, its 2nd-ranked past click 19.3 %, 3rd 9.8 %, 4th 4.7 %; never shown to
  the user before 9.9 %; shown but never clicked 1.2 %.
- Hit rate by the pick's score: 92.8 % (score > 7.6), 74.8 %, 61.6 %, 49.4 %, 38.4 %, 42.4 %, 27.5 % for
  score in (1.0, 1.64], 39.2 % for score <= 1.0. In the (1.0, 1.64] band (1,311 rows) the 2nd-ranked item
  wins more often than the pick (30.7 % vs 27.5 %): the formula is mis-ordered there.
- History is 8 days: days 0-2 have 3-item slates (20 events per user, click rate 39 % -> 15 %), days 3-7 are
  round 1 (15 events per user, 4.1 -> 5.2 items, click rate ~42 %).
- Slate order: in slates of 4+ the first and last listed items take more clicks (4 items: 25/22/21/32 % in
  round 2). Order is not by itemID. Not tested further (we do not control our position).

## H1 (rank 1). Calibrated table instead of the formula
P(click | shown, c, misses, since) counted from round-1 events (history only, each event scored with the
user's state before it), capped at 6 per axis, shrunk with 20 pseudo-counts; pick the argmax past click.
New angle vs the dead "which past click" ranker: no model, three state variables only, and the table is
counted over ALL events that showed the item (no-click events included), which is what makes it work:
- all events:            dLB +0.89 +- 0.38 (z 2.3), head-to-head +11.21 +- 2.32 (n = 2,818), on-slate 97.7 %
- restricted to top-3 of the current rule: +0.93 +- 0.38, head-to-head +11.27 +- 2.31
- clicked events only:   +0.06 +- 0.26, head-to-head +5.40 +- 2.85
- caps of 8:             -2.08 +- 0.41 (sparse cells; fragile)
Verdict: below the bar. Head-to-head is large but biased up (the new pick is on the slate only when a rival
also chose it), and the 2 % of rows that go off-slate are scored as losses although we would in fact put the
item on the slate.

## H2 (rank 2). Per-user choice model that accounts for what the item competed against
Per user, one utility per item, fitted on their own slates (multinomial logit with a no-click option, ridge
prior lam toward mu); pick the valid past click with the highest utility. New angle vs #95: utilities are per
user and item, fitted from slate competition, no features.
- lam 3, mu -1:   dLB +0.67 +- 0.33 (z 2.0), head-to-head +10.68 +- 2.79 (n = 2,079), on-slate 98.6 %
- lam 10, mu -1:  +0.66 +- 0.27 (z 2.5), head-to-head +12.01 +- 3.46 (n = 1,366), on-slate 99.2 %
- lam 1, mu -1:   -0.18 +- 0.44; lam 0.3: -6.08 +- 0.60
- mu -2: lam 1 gives +0.69 +- 0.34 (head-to-head +10.09 +- 2.67) but lam 3 gives -0.27 +- 0.21 and lam 10 gives -0.47 +- 0.20
- clicked events only (no no-click option): -1.73 +- 0.37, head-to-head -8.26 +- 2.35
- 6-day half-life on events: +0.07 +- 0.41
Verdict: below the bar and unstable in mu (sign flips), so treat as noise-level. Same lesson as H1: no-click
events carry the signal; dropping them turns the result negative.

## H3 (rank 3). Weak warm rows -> last round's most-clicked item
If the user's best score is under tau, offer the popular item (new users hit 48.7 % with it).
- tau 1.0, only if never shown to the user: dLB -0.11 +- 0.06 (0.8 % of rows change)
- tau 1.0, any:  -0.96 +- 0.14;  tau 1.3: -5.67 +- 0.33, head-to-head -19.48 +- 3.96
Verdict: dead. Warm users with a weak favourite have almost always already been shown the popular item.

## Open point for the owners (not tested, cannot be tested on the replay)
The replay scores any pick that rivals did not offer as a loss. For the current rule that is 0.3 % of rows, so
the replay is fair to it, but it penalises every challenger that deviates (H1 loses ~2 % of rows this way).
A challenger's true gain lies between its dLB and dLB + (off-slate share x its real hit rate when shown).
For H1 that upper end is roughly +1.5 to +2, still not clearly above the bar.
