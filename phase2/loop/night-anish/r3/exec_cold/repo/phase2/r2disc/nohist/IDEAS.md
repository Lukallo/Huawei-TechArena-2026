# nohist — rows without a valid past click (plus a spill-over finding for 1-click users)

Scripts (all in this folder): `explore.py` (round-2 row classes), `items.py` + `quality.py` + `dyn.py` (what wins on
new-user slates, exposure dynamics), `emu.py` (time-split emulation T=2/3/4, user-bootstrap SEs), `seg.py` (per-segment
table, round-2 exposure state and validity).

Item ids used below (all present in the ROUND-2 catalogue):
- A   = itm_034de95054a99da3614748f30778e6cd  valid the whole round
- B   = itm_26ec3536f5917e5e62dce7312387e0d5  EXPIRES 1.13 days into round 2 (this was lane A's pick for new users)
- E   = itm_ec1704e050af0e1a5138d716efb34042  valid until day 3.88 (77.7 % of round-2 rows)
- G   = itm_80aaf0d0c7b07f6e4f37baa26c3e94ad  valid the whole round

## Facts first (they bound what this scope is worth)
- Round-2 rows: brand-new users 13.4 %, users with feedback but no click 2.8 %, clicked items all expired 1.7 %.
- These rows click rarely, so they weigh far less than 18 % in the score. Round-1 analogues: new users click on 28 %
  of rows (58 % on their 1st row, 17 % on rows 13-15), no-click users 6 %, expired 7 % (n=41 rows), warm 46 %.
  => new users ~9 % of clicked slates, no-click + expired ~0.7 %. **The whole scope is ~10 % of the score**; moving it
  from 41 to 55 would be worth about +1.3 points. (b) and (c) cannot be worth more than ~0.2 points whatever the rule.
- Round-1 new users (936 users with no pre-round feedback): EVERY slate held the same two items, A (all other teams)
  and B (our lane A), plus on 85 % of rows ONE rotating third item from an "explorer" team, each third item shown
  once per user. Lane A (B) won 41.5 % of clicked slates, A 37.7 %.
- Fatigue is item-specific and strong: the same slate {A, B} goes from 57 % click rate on a new user's row 1 to 9 %
  by rows 6+, while a first-time-shown E still gets 25 % CTR at rows 10-15. Item clicked once then shown again:
  56 % CTR / 75 % win share (habit). Never clicked: win share 33 % at first show, then 24 %, 17 %, 11 % ... 9 %.
- Pre-round CTR does NOT identify the hits (correlation with round-1 win share 0.05 over 28 items): E is rank 37,
  G rank 160 by smoothed pre-round CTR. Only round-1 first-exposure win share finds them.

## Verification of the earlier claim (E 64 %, G 31 %)
Confirmed, with a qualifier: these are FIRST-EXPOSURE numbers (the explorer showed each item once per user).
- E, new users: 132/205 clicked slates = 64.4 %; lane A wins 28.8 % on those same rows. By day: 4/9, 15/22, 31/48,
  35/62, 47/64 — stable. Warm users who never clicked it: 25.0 % at first show (n=2046), 22.1 % at second (n=349),
  3/42 at shows 3-8, 3/36 at 9+.
- G: 144/464 = 31 % over all users at first exposure; new users 19/36 = 52.8 %.
- Time split (`emu.py`: hit list built from events before T only; rule = best shrunk first-exposure win share with
  >= 30 clicked first exposures, valid at t; it picks E at T=2 and G at T=3 and T=4). Rows where the pick is on the
  slate; hit vs that row's baseline (lane A for new users, shipped rule frozen at T for warm users):

| segment | T=2 | T=3 | T=4 |
|---|---|---|---|
| new users | 64.9 vs 19.5, +45.4 se 5.6 (n=174) | 50.0 vs 30.8, +19.2 se 17 (n=26) | 58.8 vs 11.8, +47.1 se 17 (n=17) |
| top valid item clicked once | 34.9 vs 22.3, +12.7 se 4.8 (n=292) | 53.8 vs 17.3, +36.5 se 10.5 (n=52) | 54.8 vs 16.1, +38.7 se 13.2 (n=31) |
| clicked twice | -6.0 se 2.8 (n=819) | -13.7 se 8.2 (n=117) | +12.9 se 9.7 (n=70) |
| 3 clicks | -23.7 se 3.1 | -11.1 se 9.3 | -15.3 se 11.0 |
| 4+ clicks | -41.0 se 3.0 | -46.9 se 5.6 | -46.5 se 5.4 |

  The hit pick is on the slate on only 2-23 % of rows (only when the explorer put it there), so its lower bound is
  1-9 and says nothing; the on-slate rows are the natural experiment for "one team adds this item to the slate",
  which is exactly what we would do. Rows with the hit present also click more (new users 40 % vs 20 %).
- NOT verified: what happens when the same hit is offered on all 15 rows. The evidence says the edge lasts ~2 shows.

## Ideas, ranked

### 1. New users: consensus item on rows 1-3, then fresh hits (13.4 % of rows, ~9 % of clicked slates)
Rule (k = rank of the row among that user's round-2 rows by timestamp; user has no feedback at all):
- k <= 3: A. It was offered by every other team in round 1 and wins 47 / 45 / 41 % of clicked slates on rows 1/2/3.
  Check what lane A returns here: it cannot be B after day 1.13.
- k = 4..8: E if valid at t, else G.
- k >= 9: G.
Evidence: exact on-slate numbers above (64 % and 53 % at first exposure, vs 35-40 % for either constant item on
rows 4-15). Segment estimate 41.5 -> roughly 47-52 (first exposure measured; later exposures ASSUMED to decay to the
35-40 % of a constant item) => **about +0.5 to +1.0 total points**. Rows 1-3 are left alone because every item is
fresh there and the consensus item is certain to be on the slate.

### 2. Users whose best valid past item has exactly ONE click: fresh hit on their first 2 rows (17.8 % of rows)
Outside my scope, but it is the larger pool. Rule: if the user's most-clicked valid item has 1 click, then on the
user's first 2 round-2 rows offer G if the user was never shown it (true for 82.7 % of round-2 rows), else E if
shown <= 1 time, never clicked, and valid at t; rows 3+ = shipped rule. Never apply at 2+ clicks.
Evidence: table above (+12.7 se 4.8, +36.5 se 10.5, +38.7 se 13.2). Pooled round 1 against the shipped rule updated
in-round (a tougher baseline): G first show 26/46 = 56.5 % vs shipped 13.0 % on the same rows; E first show 36.9 %
vs 30.0 % (n=203), E second show 42.2 % vs 26.7 % (n=45).
Touches 2/15 of 17.8 % = 2.4 % of rows; at +25 on those rows about **+0.5 points**. Extending beyond 2-3 rows is
unsupported (shows 3+ of a never-clicked hit win ~7 %).

### 3. No-click users and expired-item users (4.5 % of rows, ~0.7 % of clicked slates)
Rows 1-2: G if never shown; rows 3-4: E if shown <= 1 time and valid; otherwise lane A. Emulation n is tiny (hit on
slate: 3/4 and 5/5 wins at T=2/3 for no-click users, lane A 0), worth < 0.2 points. Substitutes for expired items
(co-click, shown-not-clicked) were NOT probed: round 1 has 41 such rows and 3 clicked slates, so nothing is
testable. Shown-but-never-clicked items are a bad choice by the fatigue table (9 % win share after 6+ shows).

### 4. (d) Do a new user's first rows matter? Yes
37 % of a new user's clicked slates fall in rows 1-3, and 55.6 % of new-user winners are an item that user already
clicked earlier in the same round, which we cannot see. That is why idea 1 keeps the consensus item early and only
spends later rows on fresh items.

## Caveats
- Two hit items carry everything; G's new-user evidence is n=36. Other candidates (fd22a6 39 % n=33, fdf0ef 39 %
  n=31, 1e40ea 29 % n=69) are no better than a constant consensus item.
- Other teams see the same pooled labels; if several switch to E/G the items stop being fresh sooner, but we then
  share credit on the slate, so the downside is limited.
- I did not run lane A on round-2 input, so I do not know what it currently offers new users after B expires.
