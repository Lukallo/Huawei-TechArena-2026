# Doctor Strange (loop r4): 5 new areas, each with one test run on round-2 labels
All numbers official scale (q from Robin's replay table) unless marked realised. SE = user bootstrap (300). h0/h1 = user halves.
Scripts and logs here: t1..t7.py / .out; own replay tables rep_r1.pkl, rep_r2.pkl (my re-implementation of missdecay matches p_r3 on 100 % of 61,610 warm rows).

## 1. The miss penalty (warm_m 0.1) was tuned on 15 game events of history; round 3 has 30  [t5.py part A]
Mechanism: warm_m was picked at the real round-2 start. When the history also holds fresh round-2 events, the best penalty moves down.
Test: pseudo-rounds inside round 2 (history cut at day 2 or 3, rows of the next 2 days; warm rows; difference vs m = 0.1, d = 0.1 kept):
| history | rows | m=0 | m=0.05 | m=0.075 | m=0.2 | ratio (1,14) |
|---|---|---|---|---|---|---|
| real start, 15 game events, days 0-2 | 25,000 | -2.24 (0.19) | -0.85 (0.11) h -0.54/-1.15 | -0.29 (0.08) | +0.37 (0.18) | +0.13 (0.11) |
| cut day 2, ~21 events, days 2-4 | 28,497 | +0.09 (0.15) | +0.24 (0.11) h +0.30/+0.17 | +0.15 (0.08) | -1.78 (0.19) | +0.13 (0.13) |
| cut day 3, ~24 events, days 3-5 | 28,391 | +0.50 (0.15) | +0.51 (0.11) h +0.60/+0.41 | +0.18 (0.07) | -2.10 (0.19) | -0.07 (0.13) |
| stale control: cut day 0, days 3-5 | 24,246 | -1.81 (0.21) | -0.85 (0.16) | -0.21 (0.10) | -0.65 (0.21) | -0.09 (0.12) |
Reading: the sign of "m = 0.05 vs 0.1" flips between the real start and both pseudo-rounds, both halves each time. The stale control
says it is the fresh round-2 events in the history, not the row date. Which regime round 3 is in is NOT settled: Luka's G run found
pseudo-rounds misled for a day-0 rule (rivals' offers are frozen inside a round, refreshed at a real start).
Per-round size (x 0.82 warm share): m = 0.05 about +0.2..+0.4 if round 3 looks like the pseudo-rounds, -0.7 if it looks like the round-2 start.
m = 0.075: +0.13 / -0.24. `ratio` is within 1 SE of m = 0.1 in all four frames (the only setting that never loses) .
Not run (next test, ~10 min): split misses by era (round-1 misses vs round-2 misses) in the pseudo-round; and the same table on round-3 labels for round 4.
Worst case: switching m on this evidence costs up to 0.7 a round. No change recommended yet; it is the largest open risk in the config.

## 2. The warm loss is a user problem, not a row problem  [t6.py part D]
68.3 % of 4,184 warm users already get their hindsight-best constant item. The top 10 % of users (418) carry 65 % of the 7.2 points
of feasible loss, the top 20 % carry 92 %. 13.7 % of users have mean q < 0.2 on our pick while their hindsight item has 0.48.
84 % of warm users get one item on all 15 rows, so rows are replicas: the effective sample for any override is ~570 users (285 a half).
Portfolio: the score is linear in rows, so mixing two items for a user never beats the better one in expectation; it only cuts variance.
Proposed: a user-level "wrong favourite" detector trained on round 2 (label = user in the loss decile), tested on round 3 labels. Not
testable yet: a detector fit and scored on the same round is the 171-override trap. Worst case 0 (nothing ships before round 4).

## 3. The replay under-credits picks that differ from our submission  [t6.py part E, t7.py]
Two effects, both from the slate containing our own submitted item: (a) an off-slate pick scores 0; (b) if our submitted item was ours
alone, it would leave the slate and every other item's share would rise by 1 / (1 - q_submitted).
Test (b), new users: on days where we submitted two different items, the item was on the slate of only 11.3 % of the other new-user rows,
so we were alone on about 89 % (2,046 rows covered). Renormalised, the round-3 new-user pick is under-credited by +0.24 official on those rows;
if the same holds on all 10,020 new-user rows the upper bound is 1.55 x 0.89 = about +1.4. Whole-table upper bound 4.79 (warm rows: the
submitted item was offered by a rival on 100 % of checked rows, so little applies there).
Test (a): warm_early_h 36 has 190 of 1,938 switched rows off-slate, charged 0.10 points; its true gain is +0.14 plus part of that.
Consequence: forecast for round 3 is low by up to ~1 point, and e36 is better than its replay number. Ordering of same-row variants unchanged. Worst case: none (accounting).

## 4. 58 % of the official total sits on no-click rows, where no label can check the model  [t1.py, t6.py part C]
Click rate rises with slate size (32 % on 1-item slates, 57-63 % on 5-6 items); q is calibrated on clicked rows (bins within 0.01) but
unclicked rows have mean q 0.59 vs 0.51. One-item slates alone are 35 % of our official total. The one known check (48.99 modelled vs 48.53 official)
is off by 0.46, which is 3x the size of the gains being gated.
Split of each official difference (75,000-row scale): clicked part / no-click part / realised on the same scale:
- r3 vs submission: +3.82 (0.22) / +2.37 (0.18) / +3.77 (0.25)
- e36 vs r3: +0.19 (0.03) / -0.05 (0.03) / +0.21 (0.04)
- alt_hits vs r3: +0.05 (0.02) / +0.10 (0.04) / +0.07 (0.02)   <- two thirds of its gain is model-only
Proposed gate: also require the clicked part (= realised, model-free) positive in both halves. Under it e36 ranks above alt_hits. Worst case: none.

## 5. Round 1 cannot validate round-2 rules, and the field already offers our round-3 pick  [t2.py, t3.py]
Round 1 -> 2: 1-click rows 79.4 % -> 17.8 %, clear-favourite rows 0.7 % -> 57.0 %, mean slate 4.74 -> 3.04 items, one-item slates 0 % -> 19.5 %
(32.5 % of clear-favourite rows). missdecay vs most-clicked on warm clicked rows (realised): round 1 +0.03 (0.05), round 2 +4.88 (0.42).
The 20-setting grid picked on round 1 gives +1.57 in round 2 against +5.31 for the round-2 best: round 1 carries no information, so every
round-2-selected rule has exactly one round of evidence and user halves do not protect against a regime change.
Rivals: on rows where our submission differed from the missdecay pick, a rival offered that pick on 99.0 % of 14,918 rows (most-clicked 100 %,
most recent 59 %). So +6.2 is catching up with the field, not an edge on it; expect more one-item slates in round 3 and less spread between teams.
Safe response: none needed beyond the config; deviations cost almost nothing on one-item slates (e36 leaves 8 such rows = 0.011 points).

## Could not test
Expiry forecast of the round-3 segment mix: the round-2 catalogue is clipped to the round window (valid_to max = window end; 95.3 % of
round-1 items are still in the round-2 catalogue). t5.py part B runs on the round-3 catalogue in under a minute once pointed at it.
