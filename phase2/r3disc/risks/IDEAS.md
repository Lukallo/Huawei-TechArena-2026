# Round-3 risks and scenarios (analyst: risks)

Candidate round-3 rules under test (from comp/ and gaps/): **warm** users -> rule D `(n - 0.1 x miss) / (1 + 0.1 x since)`
over valid past clicks (same family: `(c+1)/(s+14)`); **new** users (no feedback at all) -> most-clicked item of the
previous round valid at the row time; known users without a valid past click -> unchanged.

All numbers: round-1 / round-2 labels, clicked slates, exact when the pick is on the realised slate; LB = off-slate pick
counted as a loss; SE = user bootstrap (300 draws). "Realised" = state is the round-2 input feedback. "Emulation T" =
state also contains round-2 events before day T, test rows from day T (rivals' slates did not have that data, so the
emulation LB is pessimistic). Points are on the realised scale (ours 42.40 in round 2; official 48.53, see vector 6).

## Bottom line

1. Nothing found that argues against the two rules. The largest risks are implementation risks, not data risks:
   rule D needs per-user **exposure counts from every feedback event** (no-click events and items outside the model
   vocabulary included), and validity must be applied **per row** (13.7 % of the rows of users with a favourite in round 2 came after
   that favourite had expired; not switching would have cost 4.2 points).
2. The new-user item for round 3 is `itm_034de95054a99da3614748f30778e6cd` (3,674 round-2 clicks). Every ranking variant
   (last round, last day, last 2 days, last 7 days, new users of last round only, all-time) puts it first. All 7,448 items
   alive at the end of round 1 were in the round-2 catalogue, so it should be in the round-3 catalogue; the open risk is
   that it expires inside the round (base rate 8.4 % per item per round, 2 of the 12 items with > 100 round-1 clicks did).
   Fallback order by round-2 clicks: `...3e94ad` (2,313), `...46987b` (1,764), `...77d82a` (574), `...a6caf9` (500).
3. Under full credit the two rules are mostly **defensive** in round 3: where the field converges we match (free), and the
   remaining edge is the ~10 % of warm rows where D differs from most-clicked (edge vs a most-clicked rival: +0.5 LB to
   about +1.5 points of total if every D pick is on the slate; vs a rival in the same rule family: 0 +- 0.2).
4. The warm edge does not decay inside the round (by day +5.7 / +4.7 / +4.0 / +4.5 / +5.3 realised; emulation T=1 by
   horizon +2.1 / +2.3 / +2.4 / +2.1). No day-dependent rule is needed.
5. `check_1000.py` (this folder, 7 s) runs every data check below on the round-3 input and audits our output file against
   the rules. Self-tested on round 2 (60 PASS; it flags our round-2 new-user offers as FAIL, which is the known loss).

## Risk table

Size = points of the total round score (realised scale). "Shared" = the whole field is hit equally if it plays the same rule.

| # | Vector | Size | Evidence | Mitigation (rule) | Check at 10:00 |
|---|---|---|---|---|---|
| 1a | New-user rule not shipped or shipped wrong (wrong item, rotation, applied to the wrong users) | **-3.7** (0.3) in round 2; larger if the field's new-user slates collapse to one item | exact: 48.70 % vs 16.82 % on 3,899 clicked slates (11.5 % of clicked rows); round 1: 41.5 % on 3,976 | one item, no rotation: first valid item at the row time in the list ranked by clicks in the previous round | `check_1000.py --offers`: "new-user rows offering the most-clicked previous-round item" must be 100 % |
| 1b | Top item expires inside round 3 | expected -0.15; worst case (expires on day 0) -3.1; shared | item expiry 8.4 % per round (round 1: 5.0 %); top-30 clicked 4 / 30; > 100 clicks 2 / 12. Fallback item won 17.8-21.7 % vs 48.7 % | row-time validity + fallback = next item by previous-round clicks (round 2: correct switching 48.70 vs 48.01 for "whole-round-valid items only") | section 5 of the check prints the item sequence over the round with switch days |
| 1c | Top item missing from the catalogue | -3.3 if it happens; shared; probability < 0.1 % | 7,448 / 7,448 alive items carried from round 1 to round 2, 49 / 49 of the top-50 clicked | same fallback list | section 4 "items alive at the end of the previous round carried over" |
| 1d | Ranking picks a low-exposure or biased item | -3 to -5 on new rows if it happens | round 2: "last-day cold-state clicks" 16.8 %, "CTR, >= 1,000 shows" 21.7 %, "CTR, >= 50 shows" 5.4 % LB vs 48.7 %; pre-round -> round 1: "last day" 1.4 % LB (25 clicks max per item) | rank by raw clicks of the whole previous round, all users; require >= 1,000 shows | section 5: all four rankings agree; shows >= 5,000 |
| 1e | New users in round 3 behave differently | none measurable | rule won 41.5 % (round 1, 2-3 item slates) and 48.7 % (round 2, 3-4 item slates); day 0 about 1 / slate size, then lock-in (27 -> 71 % by day) | none needed | share of users with no feedback (round 1: 18.7 %, round 2: 13.4 % of rows) |
| 2 | Known users without a valid past click | <= 0.1 | 764 clicked slates (2.25 %), ours 22.64 % (SE 2.5); best hindsight single item 25.3 %; six a-priori alternatives 0-15.8 % LB | keep the current behaviour; never give them the new-user item (it was on 0 % of their slates) | check prints the cold share and whether cold offers were shown >= 3 times without a click |
| 3 | Rivals adopt the same rules | edge shrinks to +0.5..+1.5 vs most-clicked rivals, 0 vs the same family; no loss | D differs from most-clicked on 10-11 % of warm users at the round-3 start (20.5 % of rows in round 2) | ship D anyway: matching is free, and on differing rows D wins 46-48 % vs 27-30 % | "warm rows where rule D differs from most-clicked" ~10 % |
| 4 | State goes stale inside the round | 0 for the rule choice; level -0.5 per day | D - m2 flat by day; most-clicked level 58.9 / 58.9 / 58.5 / 57.2 by horizon (emulation T=1) | none; do not add day-dependent logic | - |
| 4b | Stale users (last event >= 5 days before the round) | 8.3 % of clicked rows at 35.0 % (others 48-50 %); nothing gains | 5 tie-breaks tested, all worse (19-32 % LB) | keep most-clicked, tie most recent (D gives the same pick on 99.2 %) | check prints the last-event age distribution |
| 5 | Favourite expires mid-round, pipeline keeps offering it | **-4.2** if broken (round 2) | 8,579 rows (13.7 % of rows of users with a favourite; 875 of 4,185 users) after expiry; our round-2 file: 0 expired offers, 100.000 % valid at the row | validity per row, pick = argmax over items valid at that row (next best) | `--offers`: "every offer valid at the row time" 100 %; "users whose offer changes within the round" |
| 6 | Leaderboard arithmetic | need r3 - rival's r3 > +0.18 (6th), > +3.24 (5th) | sums after 2 rounds: us 75.70, 6th 75.88, 5th 78.94 | see vector 6 | - |
| 7a | Rule D implemented on the click-only history of solution.py | up to the whole D gain (-0.5..-4) | `Solver._histories` keeps clicks only, model-vocabulary items only, last `hist_len` = 50 clicks | new code path must read `displayed_items` of ALL events; audit against the reference picks in `check_1000.py` | `--offers`: "warm rows: offer == D pick" should be ~100 % |
| 7b | Run time with 250k events | zero score if the budget is missed | feedback grows 100k -> 175k -> 250k events (882,500 long rows) | dry run tonight on `dry_r3_input` | time the run; budget 200 s |
| 7c | Schema / data drift | none seen between rounds 1 and 2 | config keys, columns, dtypes, id formats identical; 1 duplicate (user, timestamp) row in x_pred per round, 8-9 in feedback | - | sections 1-4 of the check |

## Vector 1. New-user rule (v1_newuser.py / .out)

Transfer test of ranking variants; pick = k-th valid item at the row time; exact on new-user clicked slates.

| ranking of the previous period | pre -> round 1 (3,976 slates): on-slate / LB | round 1 -> round 2 (3,899): on-slate / LB (SE) | round-3 top-3 from round-2 labels |
|---|---|---|---|
| clicks, whole previous round | 100 / 41.55 (1.59) | 100 / 48.70 (1.59) | 78e6cd, 3e94ad, 46987b |
| clicks, all-time | 100 / 41.55 | 100 / 48.70 | 78e6cd, (87e0d5 expired), 3e94ad |
| clicks, last 7 days (solution.py `recent_days`) | 100 / 41.55 | 100 / 48.70 | 78e6cd, 3e94ad, (87e0d5 expired) |
| clicks, last 2 days | 100 / 41.55 | 100 / 48.70 | 78e6cd, 3e94ad, 46987b |
| clicks, last day | 5.4 / 1.43 | 100 / 48.70 | 78e6cd, 3e94ad, 46987b |
| clicks of users new in the previous round | = whole round | 100 / 48.70 | 78e6cd, 3e94ad, (b34042 expired) |
| clicks made before the user's first click (cold state) | 0 / 0 | 100 / 48.70 | (b34042 expired), 78e6cd, 3e94ad |
| cold-state clicks, last day | 0 / 0 | 100 / 16.82 (1.03) | 78e6cd, 051eae, ad98ca |
| CTR, >= 1,000 shows | no item qualifies | 100 / 21.70 (1.48) | 4e97be, ab280a, 77d82a |
| CTR, >= 50 shows | 100 / 37.68 | 44.6 / 5.44 | d3c508, 0458c4, be8939 |

- "Previous round's top", "top among new users" and "last day's top" gave the same pick in round 1 -> 2 (48.70). They differ
  only when data are thin: the last-day ranking failed for round 1 (pre-round counts <= 25 per item) and the last-day
  cold-state ranking failed for round 2. Use the whole previous round, all users. CTR rankings do not transfer, and in
  round 2 CTR is also biased by personalised offers (items shown mainly to their fans).
- Fallback (item removed from the catalogue, round 2): without 87e0d5 48.01 (1.81); without 78e6cd 17.80 (0.91), on-slate
  85 %; without both 14.16. 2nd valid item 17.11 LB (on-slate 84.8 %), 3rd 7.05 (36.1 %). So the rule's value is in ONE
  item per period; the fallback is worth about a third of it.
- Expiry inside round 2: 87e0d5 expired at day 1.13, b34042 at day 3.88. Expiry is not aimed at popular items: carried
  items expire 8.4 % overall; by round-1 clicks 0: 8.5 %, 1-4: 9.0 %, 5-19: 7.0 %, 20-99: 10.3 %, >= 100: 2 of 12.
- If all rivals switch to the same item, new-user slates shrink towards one item and every team offering it scores
  ~100 % on those clicked rows. Offering anything else then loses most of 11.5 % of clicked rows. Matching is the safe play.
- Round-3 expectations: the item took 27 / 48 / 56 / 63 / 71 % of new-user clicks on days 0-4 of round 2 while present on
  99.7 % of slates. It is the favourite of 13.4 % of warm users at the round-3 start (847 users), so an expiry also moves
  those users to their next-best item (pipeline does this per row).
- New-user share: 936 users (18.7 % of rows, 12.6 % of clicked) in round 1, 668 (13.4 %, 11.5 %) in round 2.
  Each round 3,998-4,064 x_pred users come from the previous period and ~1,000 are others (round 2: 334 pre-round-only + 668 new).

Rule to ship: `rank = items by clicks in [previous window]; offer the first with valid_from <= t < valid_to`. Apply only to
users with zero feedback events. Do not restrict to whole-round-valid items and do not rotate.

## Vector 2. Known users without a valid past click (v2_cold.py / .out)

3,370 rows (4.5 %), 273 users, click rate 22.7 %, 764 clicked slates (2.25 % of clicked). 496 never clicked anything, 268 had
clicks that are all invalid now (88 % of those rows: the item expired mid-round). Mean slate 4.70, no size-1 slates.

| rule | on-slate | win when on | LB (SE) |
|---|---|---|---|
| ours as submitted (two hits: 3e94ad / b34042) | 100 | 22.6 | 22.64 (2.52) |
| new-user item | 0.0 | - | 0.00 |
| top previous-round clicks never shown to the user | 63.6 | 24.9 | 15.84 (2.27) |
| top previous-round clicks shown < 3 times | 69.9 | 19.1 | 13.35 (1.76) |
| co-click substitute (items clicked by users who clicked my items) | 43.8 | 27.5 | 12.04 (1.99) |
| valid item shown to the user the fewest times | 47.4 | 22.7 | 10.73 (2.04) |
| hindsight best single item (3e94ad, on 100 %) | 100 | 25.3 | 25.3 |

No substitute rule beats what we did; the ceiling is +0.06 points. The new-user item was on none of these slates (rivals
skip items a user saw many times without clicking: 87 % of the 110 never-clicking known users at the round-3 start were shown
78e6cd >= 5 times). Keep the current behaviour. One thing to watch: our cold ranking is a smoothed CTR, and round-2 CTR is
inflated for items offered only to their fans; confirm at 10:00 that the cold offers are mass-exposure items.

## Vector 3. Rival adaptation (v345_warm.py / .out, v8_state3.py / .out)

Plausible round-3 field: most-clicked (m2), exposure-penalised (D or (c+1)/(s+14)), and the new-user item.

| state | all three rules agree (share of warm clicked rows; pick wins) | D differs from m2 | both on slate: D vs m2 | D - m2, LB (SE) | D - (c+1)/(s+14) (SE) |
|---|---|---|---|---|---|
| realised round 2 | 74.1 %; 56.2 % | 22.9 % | 41.1 vs 19.4 (n 6,639) | +4.88 (0.43) | +0.09 (0.20) |
| emulation T=1 | 78.8 %; 66.1 % | 15.9 % | 47.9 vs 26.5 (n 3,408) | +2.22 (0.40) | -0.22 (0.21) |
| emulation T=2 | 82.6 %; 70.3 % | 11.7 % | 46.3 vs 29.2 (n 1,811) | +0.90 (0.34) | +0.07 (0.26) |
| emulation T=3 | 84.9 %; 71.7 % | 9.5 % | 48.3 vs 30.4 (n 947) | +0.61 (0.31) | +0.59 (0.26) |
| round-3 start (all data, no outcome) | - | 10.9 % of warm users (9.9 % of round-2 x_pred users) | - | - | differ on 5.1 % |

Where we match (free under full credit): new users (if rivals adopt the item) and the ~83-85 % of warm rows where all rules
agree. Where an edge remains: the ~10 % of warm rows where D differs from m2, against rivals still on m2. In points of
total: +0.5 to +0.8 (emulation LB) up to about +1.5 (10 % of warm rows x 18 pp x 0.86 warm share, if every D pick is on the slate, which is likely
once rivals have the same data: on-slate share of differing D picks was 99.1 % realised, 83-88 % in the emulation). Against a
rival in the D / CTR family the difference is zero within noise. Against a rival that skips the new-user item: +3.7.
D and (c+1)/(s+14) are interchangeable on outcome; D's differing picks were on the slate more often in the emulation
(95-97 % vs 88-91 %), which makes D the lower-variance choice.
Slates will shrink again (D pick wins 100 / 59 / 44 / 38 / 32 / 28 % at slate size 1 / 2 / 3 / 4 / 5 / 6+), so every team's
score rises; rank is decided on the rows where picks differ.

## Vector 4. Time within the round

| day | m2 LB realised | D - m2 realised (SE) | emulation T=1: m2 LB | D - m2 (SE) | emulation T=2: D - m2 (SE) |
|---|---|---|---|---|---|
| 0 | 43.3 | +5.69 (0.47) | | | |
| 1 | 47.5 | +4.70 (0.58) | 58.9 | +2.12 (0.49) | |
| 2 | 47.5 | +4.04 (0.62) | 58.9 | +2.28 (0.49) | +1.31 (0.39) |
| 3 | 49.7 | +4.48 (0.68) | 58.5 | +2.41 (0.62) | +0.39 (0.47) |
| 4 | 48.3 | +5.27 (0.76) | 57.2 | +2.09 (0.58) | +0.97 (0.47) |

- No decay of the rule's edge over the five days, in either regime. The most-clicked level itself drops about 0.5 pp per
  day with a fresh state (58.9 -> 57.2 over three days). No rule change for days 3-5.
- Rows long after the last observed click: by age of the last click on the most-clicked item at the round start,
  m2 / D win 54.8-60.1 / 57.9-62.1 (< 1 day), 39-48 / 46-52 (1-2 days), 24-39 / 37-50 (2-5 days), 32-36 / 38 (>= 5 days).
  D's gain is largest exactly on stale favourites (2-5 days: +8 to +13 pp), so the staleness adjustment is already in D
  through `since` and `miss`. By exposures since the last click: m2 57 % at 0, 37 % at 4, 22 % at 8+; D 58 / 44 / 39 %.
- Users whose last event is >= 5 days old (pre-round only; 2,799 clicked rows, 8.3 % of clicked): m2 = D = 35.0 % (SE 1.9);
  98 % of their favourites have one click. Tie-breaks by global clicks (28.0 LB), global CTR (30.8 / 31.9), oldest click
  (19.2) are all worse than "most recent". Nothing to change. At the round-3 start 1,604 known users were not in the round-2
  x_pred (top-click margin 0 for 48 % of them); expect a few hundred of them in the round-3 x_pred.

## Vector 5. Favourite expires mid-round

- Round 2: of 62,775 rows of users with a valid favourite at the round start, 8,579 (13.7 %; 875 of 4,185 users) came after
  it expired; share by day 0.8 / 12.8 / 16.2 / 17.6 / 21.1 %. After expiry 86.4 % of those rows still have a valid past
  click, 13.6 % become cold.
- Next-best pick after expiry, 3,508 clicked rows (10.3 % of all clicked): most-clicked 41.0 %, D 49.8 %, ours 39.7 %,
  all on the slate. Not switching would score 0 there: -4.2 points.
- Pipeline confirmation: in our submitted round-2 file every offer was valid at its row time (100.000 %), and on the 8,579
  post-expiry rows the expired favourite was offered 0 times (before expiry we offered it on 97.0 %). In `solution.py` the
  re-offer loop calls `self.cat.valid1(c, float(t[r]))` per row and `Guard.emit` re-checks. The new D code path must keep
  that per-row evaluation (argmax over items valid at the row, not a per-user pick).
- 15.6 % of known users enter round 3 with an all-time favourite that is already dead (round 2: 2.2 % of rows); their warm
  rows won 38.2 % vs 47.3 %. 16.4 % of historical click events are on items that will not be in the round-3 catalogue.

## Vector 6. Score scale and leaderboard (v6_scale.py / .out, v6b_se.py)

- Sums after two rounds: us 75.70 (27.17 + 48.53), 6th 75.88, 5th 78.94. Round 3 moves the average by a third of the
  round difference: we pass the 6th if our round-3 score exceeds theirs by **> 0.18**, the 5th by **> 3.24** (or by 1.62
  in each of rounds 3 and 4). The 7th sits inside the same 0.18. No absolute round-3 score guarantees a place.
- Official vs realised: 27.17 vs 24.90 (x 1.091) and 48.53 vs 42.40 (x 1.145). None of the definitions tried reproduces
  both (micro, macro by user 24.83 / 47.67, macro by day, excluding size-1 slates, known users only, day subsets). Treat
  one realised point as about 1.1 official points; the cause is unexplained.
- Noise: user-bootstrap SE of our round-2 level 0.61; SE of the difference between two near-identical strategies 0.17.
  A 0.18 gap is inside one SE of a strategy difference, so 6th / 7th / 8th will be decided by who has any edge at all.
- Scenarios for the round-3 difference vs a given rival (realised points; multiply by ~1.1):

| rival plays | we play D + new-user item | reading |
|---|---|---|
| same two rules | 0 +- 0.2 | stay 8th unless they slip |
| most-clicked + new-user item | +0.5 .. +1.5 | passes 6th and 7th, not 5th |
| D family, no new-user item | +3.7 (round-2 size) | passes 5th if the 5th is such a team |
| round-2 style of ours (no D, wrong hit) | +8.4 (0.5) on round-2 data | |

  On round-2 data the two rules together give 50.8 realised (about 58 official), above the best official round-2 score
  (52.16). If the scale factor holds, no team played both in round 2; that is the room for the 3.24.

## Vector 7. Data and pipeline (v7_schema.py / .out, v8_state3.py / .out)

- Round 1 vs round 2 inputs: identical config keys (only round_id, window, row counts, hashes differ), file names,
  columns, parquet dtypes, id formats (36 characters), 5,000 users x 15 rows, all row times in the window, rows sorted by
  time. One duplicate (user, timestamp) x_pred row in each round; 8 / 9 duplicate (user, timestamp) feedback events.
- Round-2 feedback = round-1 labels exactly (174,998 events). So round-3 feedback should equal the round-2 labels:
  **249,998 events, 882,500 long rows**, max timestamp 1737244798. Expected window [1737244800, 1737676800].
- Catalogue validity is clipped to the round window (`catalog_policy: available_in_round_window`): `valid_to == window end`
  means "alive at the end", not "expires". 7,378 items are alive at the end of round 2. Round 2: 7.8 % of items expire
  mid-round (round 1: 4.7 %), 7.0 % arrive mid-round (never offered by anyone).
- Per-user history: max 50 events and 42 clicks per user after round 2 (`hist_len` = 50 is not binding in round 3; it can
  bind in round 4). Median 68 distinct displayed items per user.
- Round-3 start state (assuming all alive items carry over): warm 95.4 % of known users, cold 4.6 % (never clicked 1.7 %,
  all clicks expired 2.9 %). Top-click margin 0 for 8.1 % of round-2 x_pred users (it was 25 % of clicked rows in round 2), so the tie cases that cost us most are rarer.

## 10:00 checklist (round-3 input)

Run first (7 s, read-only; exits with PASS / WARN / FAIL lines):

    source C:/Users/luka/Documents/Huawei/Huawei-TechArena-2026/.venv/Scripts/activate
    PYTHONUTF8=1 python C:/Users/luka/AppData/Local/Temp/claude/aa3ac8f2a158dced/87e5f0f1-1cd6-4ef3-a3bb-0348b1bbf8d5/scratchpad/r3disc/risks/check_1000.py \
      --input C:/Users/luka/Documents/Huawei/phase-2-round-3-input \
      --prev-input C:/Users/luka/Documents/Huawei/phase-2-round-2-input \
      --prev-labels C:/Users/luka/Documents/Huawei/phase-2-round-2-labels.csv

Then again with `--offers OUR_OUTPUT.csv` (rowid,itemID) before submitting.

1. Section 1: config keys, `format_version` 3, `catalog_policy`, window starts at 1737244800 and is 5 days, sha256 of all files,
   column names and dtypes. Any FAIL here: stop and read the files by hand.
2. Section 2: feedback has 249,998 events, all before the window, event set and clicks identical to the round-2 labels.
   If not identical, the state we tuned on is not the state we get.
3. Section 3: 75,000 rows, 5,000 users x 15, share of users with no feedback (expected 9-19 % of rows). Below 5 % or above
   20 % prints WARN: the new-user rule then matters less / more than planned.
4. Section 4: every item alive at the end of round 2 is in the catalogue (7,378 expected); mid-round expiry below 15 %.
5. Section 5: the top item is `...78e6cd` under all four rankings, it is in the catalogue, and the printed sequence shows
   which item new users get on which days. If the top item expires mid-round the line is WARN and the sequence shows the
   fallback (`...3e94ad` expected). If the top item is not `...78e6cd`, re-read the feedback before trusting anything.
6. Section 6: warm / cold / new row shares (round 2: 82.1 / 4.5 / 13.4); D differs from most-clicked on about 10 % of warm
   rows (WARN outside 4-30 %); share of warm rows after a favourite expiry; max clicks per user <= 50.
7. With `--offers`: 75,000 rows, every offer in the catalogue and valid at its row time (must be 100.000 %); new-user rows
   offer the ranked item on 100 %; warm rows: offer == D pick close to 100 % (the script computes D, most-clicked and
   (c+1)/(s+14) independently from the raw feedback, so a low match means the implementation reads a different history);
   cold offers not items the user was shown >= 3 times without a click; share of users whose offer changes in the round.
8. Time the full run on the real input (budget 200 s; 250k events).

Tonight, before the input exists: `python make_dry_r3.py OUT_DIR [--expire-top 2.5]` builds a dry-run round-3 input
(feedback = round-2 labels, round-2 catalogue rolled forward with 8.4 % expiry, 600 unseen users). A copy with the top item
expiring at day 2.5 is in `dry_r3_input/` (194 MB). Use it to time the pipeline and to run step 7 on the new code; the check
on it passes with one expected WARN (top item expires) and shows D differing on 11.1 % of warm rows.

## Files (this folder)

common.py, warm.py (loaders, per-row picks for m2 / D / R1 / A at a history cut); v1_newuser.py (ranking transfer, fallbacks,
round-3 candidates); v2_cold.py (no-valid-click users, stale users); v345_warm.py (agreement classes, by day / staleness,
expiry; writes tab_T0..3.pkl); v6_scale.py, v6b_se.py (score definitions, expiry by popularity, SEs); v7_schema.py (round-1
vs round-2 inputs, catalogue carry-over); v8_state3.py (round-3 start state); check_1000.py (10:00 checks; self-test output
check_selftest_r2.out, dry-run output check_dry_r3.out); make_dry_r3.py (dry-run input). Each v*.py has a matching .out.

## Caveats

- The official-score definition is not reproduced (vector 6); all sizes are on the realised scale.
- Vector 3 is accounting on realised round-2 slates, not a simulation of clicks under a changed field: how users click when
  slates shrink to 1-2 items is not observed beyond the slate-size table.
- The emulation rows overlap across T and its LB counts picks no rival could have made as losses.
- The new-user rule has two transfers behind it (pre -> 1, 1 -> 2), both with an item a rival showed on ~every row of the
  previous round. In round 2 the top item had 19,322 shows (not 75,000) and 3e94ad had more shows (30,122) with fewer clicks;
  the click ranking is unambiguous, but this is the first round where exposure was not uniform.
- The new-user share and the user mix of the round-3 x_pred are unknown until 10:00.
- The pipeline was not run on the dry-run input here; timing is unmeasured.
