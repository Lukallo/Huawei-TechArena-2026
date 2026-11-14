# Where we lose points, and the best round-3 rule per segment

Scope: realised round 2 (33,934 clicked slates, ours 42.40 %). All win rates are EXACT on realised slates; a pick that
is off the slate counts as a loss (LB). SEs are user-bootstrap (300 draws). "Halves" = md5(user) % 2.
History for every rule = round-2 feedback (pre-round + round 1), catalogue validity, row time. Nothing from inside round 2.

## Headline

| # | Rule (round 3) | Realised round 2, exact | Emulated round 3 (vs mode 2) | Confidence |
|---|---|---|---|---|
| 1 | **New users: offer the most-clicked item of the previous round that is valid at the row** | 48.70 % vs our 16.82 % on 3,899 slates, 100 % on-slate; **+3.66 (0.32) total points**; halves 49.8 / 47.4 | not emulable (no new users appear mid-round); second test one round earlier: 41.5 % on 3,976 round-1 slates of users new in round 1, 100 % on-slate | high |
| 2 | **Warm users: rule D = (n - 0.1 x miss) / (1 + 0.1 x since)** over valid past clicks, tie: most recent click | warm 51.86 % vs mode 2 47.05 %: **+4.81 (0.42) warm = +4.1 total**; halves +5.2 / +4.4; pick on slate 99.8 % | T=1 +2.22 (0.41), T=2 +0.90 (0.33), T=3 +0.64 (0.32), T=4 +1.12 (0.40) warm LB | medium: sign stable in all 5 tests, size shrinks once round-2 events are in the history |
| 3 | Known users with no valid past click: keep what we did | 22.64 %; no a-priori rule beat it | - | segment is 2.25 % of clicked rows |

Both together on realised round 2: **50.84 % LB vs 42.40 % (+8.44, SE 0.52; halves +9.18 / +7.69)**; vs plain mode 2 (43.02 %) +7.81 (0.49).
With n - 0.2 x miss instead of D: 51.19 % (+8.79, SE 0.57), but that variant is weaker in the emulation (T=3 -0.33).
Realistic round-3 expectation: rule 1 about +3.5 if round 3 again has ~11 % of clicked rows from new users;
rule 2 about +0.5 to +1.0 (emulation), not the +4 seen on realised round 2.

n = clicks of the user on the item; miss = exposures of the item to the user without a click on it (rows where another
item was clicked AND rows with no click at all); since = exposures of the item after the user's last click on it.
If n - 0.1 x miss <= 0 the score is n - 0.1 x miss (no division).

## 1. Decomposition of the 42.40 % (p1_decomp.py, p7_points.py)

Corrections to the brief: new users are 13.4 % of ROWS but 11.49 % of CLICKED rows (they click less: 38.9 % vs 46.2 %).
Warm users are 86.26 % of clicked rows. The user's most-clicked item was on the slate on 100 % of warm clicked rows.

Points-available table (p7_points_D.out). share = % of clicked rows; rule = rule 1 / rule D / ours-as-submitted for nopast;
gain = share x (rule - ours), total-score points, exact LB; ceiling = share x (class ceiling - ours), where the class ceiling
for warm rows is "the winner is one of the user's valid past clicks" (90.1 %).

| Segment | share | ours | mode 2 | rule | pick on slate | gain (SE) | ceiling |
|---|---|---|---|---|---|---|---|
| ALL | 100.00 | 42.40 | 43.02 | 50.84 | 99.8 | **+8.44 (0.52)** | 49.07 |
| new users | 11.49 | 16.82 | - | 48.70 | 100.0 | **+3.66 (0.32)** | 9.56 |
| known, no valid past click | 2.25 | 22.64 | - | 22.64 | 100.0 | 0.00 | 1.74 |
| warm | 86.26 | 46.32 | 47.05 | 51.86 | 99.8 | **+4.77 (0.38)** | 37.77 |
| new, day 0 / 1 / 2 / 3 / 4 | 3.70 / 2.47 / 2.02 / 1.73 / 1.57 | 19.8 / 19.0 / 12.7 / 11.9 / 17.1 | - | 30.0 / 46.7 / 56.3 / 62.6 / 70.9 | 100 | +0.38 / +0.69 / +0.88 / +0.88 / +0.84 | |
| warm, day 0 / 1 / 2 / 3 / 4 | 20.9 / 17.2 / 16.5 / 16.1 / 15.6 | 43.0 / 46.6 / 46.7 / 48.7 / 47.6 | 43.3 / 47.5 / 47.6 / 49.7 / 48.3 | 48.9 / 52.1 / 51.7 / 54.1 / 53.5 | 99.6+ | +1.23 / +0.93 / +0.82 / +0.87 / +0.92 | |
| warm, 1 past click | 3.04 | 65.66 | 65.66 | 65.66 | 100 | 0.00 | 0.00 |
| warm, 2 / 3 past clicks | 3.89 / 4.76 | 45.8 / 38.0 | 46.2 / 38.2 | 50.9 / 46.0 | 100 | +0.20 / +0.38 | 1.02 / 1.95 |
| warm, 4 / 5 / 6 / 7 past clicks | 5.36 / 5.61 / 6.60 / 6.24 | 30.7 / 30.9 / 30.8 / 33.3 | 31.2 / 31.8 / 31.2 / 33.7 | 42.7 / 41.0 / 37.4 / 43.8 | 99.6+ | +0.64 / +0.57 / +0.43 / +0.65 | 2.65 / 3.02 / 3.82 / 3.58 |
| warm, 8+ past clicks | 50.76 | 52.95 | 53.89 | 56.70 | 99.8 | +1.90 (0.25) | 21.72 |
| warm, distinct clicked items 1 / 2 / 3 | 5.31 / 8.29 / 9.78 | 69.5 / 51.7 / 43.4 | 69.5 / 52.0 / 44.7 | 69.5 / 57.2 / 52.2 | 99.9+ | 0.00 / +0.45 / +0.86 | 0 / 2.19 / 4.21 |
| warm, distinct 4 / 5 / 6+ | 11.61 / 12.58 / 38.69 | 45.5 / 41.8 / 44.4 | 46.1 / 42.1 / 45.4 | 53.4 / 48.3 / 48.9 | 99.7+ | +0.92 / +0.82 / +1.72 | 5.39 / 6.34 / 19.64 |
| warm, top-click margin 0 | 25.05 | 30.90 | 31.58 | 38.67 | 99.8 | **+1.95 (0.25)** | 14.19 |
| warm, margin 1 | 21.25 | 36.58 | 37.33 | 47.14 | 99.5 | **+2.24 (0.28)** | 10.43 |
| warm, margin 2 | 11.70 | 39.92 | 40.23 | 42.72 | 99.7 | +0.33 (0.11) | 5.54 |
| warm, margin 3 / 4 / 5+ | 7.36 / 5.02 / 15.88 | 49.8 / 56.0 / 83.7 | 50.9 / 57.1 / 84.5 | 50.9 / 57.1 / 84.5 | 100 | +0.08 / +0.06 / +0.12 | 3.26 / 1.98 / 2.36 |
| warm, clicked in round 1: no / yes | 10.79 / 75.46 | 33.3 / 48.2 | 33.3 / 49.0 | 38.0 / 53.8 | 99.8+ | +0.50 / +4.27 | 6.26 / 31.51 |
| slate size 1 / 2 / 3 | 13.76 / 18.04 / 22.74 | 100 / 53.2 / 37.0 | 100 / 54.9 / 37.5 | 100 / 59.0 / 46.6 | 99.8+ | 0 / +1.04 / +2.19 | 0 / 8.04 / 13.00 |
| slate size 4 / 5 / 6+ | 25.91 / 12.67 / 6.88 | 26.5 / 21.3 / 15.5 | 26.9 / 22.0 / 15.5 | 38.9 / 31.0 / 26.6 | 99.5+ | +3.21 / +1.23 / +0.77 | 16.12 / 7.42 / 4.49 |

Row index within the user's 15 rows: our win rate rises from 41.0 % (row 0) to about 44 % (rows 11-13); no row-specific
loss beyond the day effect (p1_decomp.out). Realised winner class per segment (share of segment winners):
- new: 58.7 % the two top round-1-clicked items, 35.9 % other top-20 hits, 5.4 % one further item. We offered none of the top two.
- known, no valid past click: 36.0 % top-20 hits, 32.6 % other items never shown to the user, 31.4 % items shown before and not clicked.
- warm: 47.0 % most-clicked, 37.9 % another past click (present on 20,416 slates, wins 54.3 % of those), 5.2 % most recent, 9.9 % items the user never clicked.

The losses sit in two places: new users (we offered the wrong hit) and warm users whose top two items are tied or one click apart
(46 % of clicked rows, mode wins only 31.6 % / 37.3 % there).

## 2. New users (p2_new.py, p2_rules.py, p2_r1check.py, p10_new3.py)

Facts (668 users, 10,020 rows, 3,899 clicked slates):
- Their slates held only FIVE distinct items in the whole round (mean slate 3.65). Labels = rank by round-1 clicks:

| item | round-1 clicks / shows | valid to (day) | on slates | wins | win when present | by day 0..4 |
|---|---|---|---|---|---|---|
| r1rank1 | 4,086 / 75,000 | 5.00 | 3,889 | 1,872 | **48.1 %** | 27 / 48 / 56 / 63 / 71 |
| r1rank0 | 4,749 / 74,982 | 1.13 (expires) | 1,406 | 417 | 29.7 % | 30 / 27 / - / - / - |
| r1rank6 | 197 / 1,318 | 5.00 | 3,899 | 846 | 21.7 % | 23 / 26 / 21 / 18 / 17 |
| r1rank2 (our offer, 3,315 rows) | 827 / 5,783 | 3.88 (expires) | 3,315 | 552 | 16.7 % | 20 / 19 / 13 / 11 / - |
| r1rank29 | 45 / 68 | 5.00 | 1,738 | 212 | 12.2 % | 0 / 14 / 14 / 10 / 12 |

- r1rank0 and r1rank1 were offered by a rival on every round-1 row (75,000 shows); they are also the two top-clicked items
  of users new in round 1. No item that was never shown before, no mid-round arrival, and no consensus-only pick won anything here.
- Before a new user's first click in the round, every slate item wins about equally (20-27 %, i.e. about 1 / slate size).
  After it, the first-clicked item wins 72-85 % when present; repeat-of-previous-click rate is 73 %. r1rank1 also wins
  32 % when it was NOT the first click (r1rank6 8.6 %, r1rank2 5.7 %). So the top hit has real extra appeal, and loyalty then locks it in.

A-priori rules, exact (all 100 % on-slate unless noted):

| rule | win % | vs ours (SE) | halves | by day 0..4 |
|---|---|---|---|---|
| ours (submitted) | 16.82 | - | 16.1 / 17.7 | 19.8 / 19.0 / 12.7 / 11.9 / 17.1 |
| **top round-1-clicked item valid at the row** (r1rank0 until it expires, then r1rank1) | **48.70** | **+31.88 (2.20)** | 49.8 / 47.4 | 30.0 / 46.7 / 56.3 / 62.6 / 70.9 |
| same, restricted to items valid for the whole round (r1rank1 always; on-slate 99.7 %) | 48.01 | +31.19 (2.41) | 49.4 / 46.4 | 27.1 / 47.8 / 56.3 / 62.6 / 70.9 |
| top clicks of users new in round 1 / top first-event clicks / top no-prior-click-user clicks | 48.70 | same pick | | |
| 2nd round-1-clicked valid item (on-slate 84.8 %) | 17.11 | +0.28 (0.97) | | |
| top win-when-present among round-1-new users (>= 200 presences) | 24.65 | +7.82 (0.74) | | |
| top round-1 CTR, >= 50 shows (on-slate 44.6 %) | 5.44 LB | -11.39 (1.14) | | |
| reference, hindsight best single item per day | 48.94 | | | |

The rule reaches the hindsight ceiling of single-item policies (48.70 vs 48.94). Same rule one round earlier (pre-round clicks ->
round 1, 3,976 clicked slates of users new in round 1): 41.5 %, 100 % on-slate; the 2nd and 3rd pre-round items were on 9.8 % / 0.8 % of slates.

For round 3: the top item by round-2 clicks, both overall (3,674) and among users new in round 2 (1,872), is r1rank1, alive at the
end of round 2. Next in the list: r1rank6 (2,313 overall / 846 new-user clicks, alive), r1rank29 (1,764 / 212, alive);
r1rank2 and r1rank0 expired during round 2. Implement by rule, not by id: rank items by clicks in the latest round, take the first
one valid at the row timestamp in the round-3 catalogue.

Catalogue reading: 7,448 of 8,006 round-2 items carried over from round 1 (valid_from = round start); the 558 items with
valid_from inside the round are all new to the catalogue and appeared on ZERO slates in round 2 (no team offered one), so their
appeal is unmeasured. 628 items expired mid-round; they made 13.0 % of slate entries and won 29.6 % when present, with no
last-day effect (26.5 % in the last half day, 23.2 % / 24.8 % earlier). The only use validity has here is the fallback order above.

Known users with no valid past click (764 clicked slates, 2.25 %): 65 % never clicked anything in >= 10 earlier rows, 35 % clicked
items that are no longer valid. Ours 22.64 %. Tested and worse: top hit never shown to the user 15.84 % LB (63.6 % on-slate, 24.9 %
when on), top hit with CTR >= 10 % never shown 20.94 % LB (80.9 % on-slate, 25.9 % when on), user's most-shown item 0 % on-slate.
The "everybody" items that these users saw 15 times and never clicked were on none of their slates. Items shown 1-2 times before
win 23.8 % when present, never-shown items 20.3 %: no usable skip signal at this sample size. Hindsight single item per day: 27.5 %.
Ceiling of the whole segment is about 0.1 point; leave as is.

## 3. Warm users: which past click wins (p3_expo.py, p3_desc.py, p3_rules.py, p8_decay.py, p9_final.py, p11_loyal.py)

The hint plot (click rate of an item for a user, round 2, by prior clicks x prior exposures without a click; p3_expo.out):

| prior clicks \ prior non-click exposures | 0 | 1 | 2 | 3 | 4 | 5 | 6+ |
|---|---|---|---|---|---|---|---|
| 0 | 11.4 | 6.7 | 4.6 | 3.4 | 2.3 | 1.9 | 1.0 |
| 1 | 31.1 | 19.0 | 13.9 | 11.0 | 8.3 | 6.1 | 4.3 |
| 2 | 46.3 | 31.2 | 23.5 | 20.4 | 16.4 | 13.9 | 7.9 |
| 3 | 55.7 | 42.0 | 30.9 | 24.6 | 22.8 | 20.3 | 11.7 |
| 5+ | 74.0 | 63.9 | 55.7 | 50.3 | 48.1 | 41.6 | 27.9 |

Two clicks in two exposures (46 %) beats five-plus clicks with six-plus misses (28 %). Round 1 shows the same shape.
Click count alone is the wrong statistic; exposures without a click carry about as much information.
Same for exposures since the last click (3+ prior clicks: 43.5 % at 0, 24.5 % at 2, 9.0 % at 8+).

Mode-2 win rate by the mode item's own record (realised round 2): 2 clicks / 0 misses 63 %, 2 clicks / 12+ misses 19 %,
3 clicks / 8-12 misses 29 %, 6+ clicks / <= 4 misses 98-100 %. By exposures since its last click: 57 % at 0, 48 % at 2, 31 % at 5, 22 % at 8+.
On 17.1 % of warm rows the mode is one of the two items a rival showed on every round-1 row (mode wins 40.7 % there vs 48.4 % elsewhere).

When another past click wins (12,604 slates, 43.1 % of warm): the winner has fewer misses than the mode on 75.8 %, a higher
click rate on 75.1 %, fewer exposures since its last click on 59.9 %, the same click count on 28.3 %, a positive head-to-head record
against the mode on 28.3 % (negative 4.6 %), a more recent click on only 15.4 %, more round-1 clicks on 0.9 %.

Exact rule tests, warm rows, history = feedback (p3_rules.out, p8_decay.out). dLB vs mode 2 (47.05 %, on-slate 100 %):

| rule (argmax over valid past clicks) | on-slate | win when on | dLB (SE) | halves | where it differs and is on slate: rule vs mode |
|---|---|---|---|---|---|
| n - 0.1 x miss | 99.9 | 51.76 | +4.65 (0.39) | +5.18 / +4.13 | 42.5 vs 18.2 |
| **n - 0.2 x miss** | 99.0 | 52.77 | **+5.22 (0.50)** | +5.24 / +5.20 | 40.5 vs 21.4 |
| n - 0.3 x miss / 0.5 / 1.0 | 97.3 / 94.2 / 86.7 | 53.05 / 52.91 / 49.97 | +4.57 / +2.79 / -3.72 | | |
| n / (shows + 4) | 98.3 | 52.98 | +5.04 (0.55) | +5.17 / +4.92 | 40.2 vs 23.7 |
| **D: (n - 0.1 x miss) / (1 + 0.1 x since)** | 99.8 | 52.03 | **+4.81 (0.42)** | +5.18 / +4.44 | 41.0 vs 19.4 |
| n / (1 + 0.25 x since) | 98.8 | 50.59 | +2.95 (0.41) | +3.74 / +2.16 | 38.6 vs 20.5 |
| head-to-head: n + (times it beat the mode - times it lost to it) | 99.9 | 49.20 | +2.11 (0.26) | +2.32 / +1.90 | 40.5 vs 17.0 |
| n - 0.25 x skips (another item clicked) / n - 0.25 x blank (no click at all) | 99.7 / 98.6 | 49.05 / 52.31 | +1.86 / +4.54 | | |
| round-1 clicks weighted x1.5 .. x5 over pre-round clicks | 100 | 47.18 | +0.13 (0.09) | | |
| clicks on pooled slates first (slate size > 3) | 99.9 | 47.34 | +0.24 (0.10) | | |
| most recent click | 88.4 | 47.71 | -4.86 (0.49) | | |
| time-decayed clicks, half-life 0.5 .. 4 days | 94-99.7 | | -1.39 .. -0.08 | | |
| raw n / shows | 66.6 | 46.86 | -15.83 (0.95) | | |
| per-user choice model (MNL with outside option, MAP), best of 14 settings | 98.7 | 52.52 | +4.77 (0.46) | | no better than the one-line rule |
| gradient-boosted ranker, trained on the other user half | 91-97 | 52-55 | +2.4 .. +3.9 | | picks off-slate items, loses to the one-line rule |

Recency of round-1 clicks and pooled-versus-organiser slates add almost nothing; the exposure record is the signal.
No-click rows matter more than rows where a rival item was clicked (blank +4.5 vs skips +1.9 at the same weight): a no-click row is data.

## 4. Round-3 emulation inside round 2 (p4_emu.py, p9_final.py, p11_loyal.py, p5_learn.py)

History = feedback + round-2 events before day T; test = round-2 clicked rows from day T. Warm rows; dLB vs mode 2 computed on
the SAME extended history (SE). [EST] values an off-slate pick at 0.8 x the win rate of the rule's differing on-slate picks
(calibration: assumes a rival's choice to offer an item says nothing about the user beyond the history features; unverified).

| rule | realised (history = feedback) | T=1 (24,548 rows) | T=2 (18,306) | T=3 (12,076) | T=4 (5,957) |
|---|---|---|---|---|---|
| mode 2 level, LB | 47.05 | 58.41 | 64.12 | 66.67 | 67.67 |
| **D: (n - 0.1 x miss) / (1 + 0.1 x since)** | +4.81 (0.42) [+4.88] | +2.22 (0.41) [+2.98] | +0.90 (0.33) [+1.55] | +0.64 (0.32) [+1.27] | +1.12 (0.40) [+1.85] |
| G: (n + head-to-head) / (1 + 0.1 x since) | +3.72 (0.38) [+3.85] | +2.33 (0.39) [+3.03] | +0.57 (0.33) [+1.07] | +0.92 (0.33) [+1.46] | +1.31 (0.44) [+1.79] |
| B: n + head-to-head vs the mode | +2.11 (0.26) [+2.14] | +2.11 (0.32) [+2.34] | +0.72 (0.27) [+0.96] | +0.71 (0.31) [+0.95] | +1.14 (0.40) [+1.38] |
| A: n - 0.1 x miss | +4.65 (0.39) [+4.69] | +1.93 (0.38) [+2.54] | +0.70 (0.30) [+1.04] | +0.13 (0.31) [+0.41] | +0.60 (0.39) [+0.92] |
| A2: n - 0.2 x miss | +5.22 (0.50) [+5.53] | +2.15 (0.43) [+3.11] | +0.36 (0.40) [+1.25] | -0.33 (0.41) [+0.56] | +0.32 (0.49) [+1.32] |
| n / (1 + 0.25 x since) | +2.95 (0.41) | +1.65 (0.39) | +0.54 (0.33) | +0.72 (0.30) | +0.30 (0.46) |
| clicks decayed 0.9 per later click / (1 + 0.1 x since) | +1.78 (0.32) | +1.56 (0.34) | +0.81 (0.31) | +0.98 (0.28) | +1.31 (0.37) |
| boosted ranker trained on round-2 rows before T (the round-3 procedure), margin 0.1 | - | +0.15 (0.49) | -0.39 (0.36) | -0.63 (0.37) | - |

Reading:
- D is positive in all five tests and in both user halves of each (T=3 +0.35 / +0.93, T=4 +1.04 / +1.21). The emulation rows overlap (T=1 contains T=2..4), so these are not five independent confirmations.
- The gain shrinks from +4.8 to about +0.6..+1.1 once round-2 events are in the history. Staleness is not the reason (realised gain of n - 0.2 x miss by day: 7.2 / 5.0 / 4.0 / 4.4 / 4.9). The reason is history composition: after round 2's small, targeted slates the most-clicked item is a much better favourite (mode 2 wins 64-68 % in the emulation against 47 % realised), and the margin-0/1 group falls from 46 % of warm rows to 37 % (T=2), 29 % (T=3), 25 % (T=4).
- In the emulation, where D differs from the mode and its pick is on the slate, D wins 46-55 % and the mode 24-30 % on those same slates. The LB loss comes from the 12-20 % of differing picks that no rival offered (rivals in the emulation only know the stale history; in round 3 they will know all of it, so the on-slate share should be higher).
- A learned ranker does not transfer across the regime change and is worse than the one-line rules. Do not ship one.
- Emulated winner classes at T=3: mode 66.7 %, another past click 29.9 %, seen-never-clicked 2.5 %, never shown 0.9 %. Mode win by top-click margin: 0: 41.7 %, 1: 46.6 %, 2: 56.9 %, 3: 64.0 %, 4: 70.8 %. The remaining points are still in the low-margin rows.

## Ranked round-3 rules

1. No-history users: first item valid at the row in the list of items ranked by clicks in the latest round (round 2). Exact +3.66 (0.32) on round 2; 41.5 % on round 1. Replaces our hit choice, which won 16.8 %.
2. Warm users: rule D instead of mode 2 / the rival-switch choice model. Exact +4.8 warm on realised round 2; +0.6..+2.2 warm in the emulation. Conservative fallback with the same sign everywhere: B (n + head-to-head), +0.7..+2.1.
3. Drop the rival-switch layer of model_r2ad: it cost 0.62 (0.16) against plain mode 2 on realised round 2, and rule D already contains the useful part of "a rival item beats our favourite" through misses and exposures since the last click.
4. Known users with no valid past click: unchanged.
5. Untested, no evidence either way: items arriving mid-round (7 % of the catalogue, never offered by anyone in round 2).

Pseudo-code for D, per user (history = all feedback rows of the user, including rows with no click):

    for each row of the user at time t:
        cand = items the user clicked at least once and valid_from <= t < valid_to
        for i in cand:
            n = clicks on i; shows = rows where i was displayed; miss = shows - n
            since = rows where i was displayed after the user's last click on i
            base = n - 0.1 * miss
            score = base / (1 + 0.1 * since) if base > 0 else base
        offer argmax score (tie: most recent click)

## Files (all in this folder)

load.py, feat.py, cand.py, rules.py (shared loaders / features / rule set); p1_decomp.py (segments, winner classes);
p2_new.py, p2_rules.py, p2_r1check.py, p10_new3.py (new users, no-valid-click users, catalogue); p3_expo.py (exposure plot tables),
p3_desc.py (why the mode loses), p3_rules.py, p8_decay.py, p11_loyal.py (rule grids), p6_mnl.py (choice model), p5_learn.py (boosted ranker
and transfer test), p4_emu.py, p9_final.py (emulation, shortlist), p7_points.py (points table; `python p7_points.py 0.1 D`). Each has a matching .out.

## Caveats

- The realised score here (42.40 %) is the brief's exact definition; the official 48.53 is on another scale. Gains are in the 42.40 scale.
- Rule D's two weights were picked from small grids on the full realised data (both halves agree for every grid point near it);
  the shortlist in section 4 was chosen after seeing all regimes, so the emulation figures for D carry some selection optimism.
- Rule 1 was exact because a rival already put that item on every new-user slate. Offering it ourselves keeps it on the slate regardless.
  If the item is missing from the round-3 catalogue the fallback (next by round-2 clicks) won only 21.7 % in round 2.
- On-slate evidence says nothing about the 13.8 % of clicked rows where our item was the only one on the slate: every rule here
  keeps the same pick on those rows (D pick on slate 100 % for slate size 1).
