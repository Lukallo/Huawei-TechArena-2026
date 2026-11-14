# ERRORMAP — round-3 policy (Robin, round 0, 14 Nov night)

Policy = bestresp `pick(mode='rival', rival_thr=0.7, tie_decay=0.95, tie_consensus=0, own_prev=our r1 offers)`; rows it
does not cover (no valid past click) use our realised round-1 offer as a proxy for lane A / cold lane.
Yardstick = LB (pick must be on the real round-1 pooled slate and be the click). Rows = clicked round-1 rows.
Frames: **emu T=3** (history = pre-round + round-1 days 0-2, test days 3-4; 12,181 clicked rows) is the main frame for warm
rows; **emu T=1** (test days 1-4, stale 0-3 d, 24,922 rows) is the "full round" frame for staleness; **r1 realised T=0**
(history = pre-round only, our real round-1 offers) is the only frame with cold / no-history rows in volume.
r2 share = share of the 75,000 real round-2 x_pred rows in that segment (history = r2in feedback, pick = round-3 policy
run on r2in). **Points lost (r2-weighted)** = r2 share x (ceiling - ours) / 100, on the 0-100 overall scale.

## How each ceiling is estimated
- **Warm rows: hindsight taste ceiling.** For each test row, offer the valid item maximising history clicks + w x the
  user's clicks on their OTHER clicked test rows (past and future, never the row's own outcome), tie -> most recent;
  w in {0, 0.5, 1, 2, 1000}, the best w per segment is the ceiling (w=0 is the anchor rule, so ceiling >= anchor).
  It knows the user's in-round taste, which no policy can see at x_pred time -> an upper bound, but a realistic one
  (whole-frame: 54.1 at T=3, 54.4 at T=1, vs ours 52.25 / 46.80). The hard oracle "click is a valid past click" is
  81.6 / 78.6 and is shown only for reference.
- **No-history rows (cold, never clicked, expired): best single item per UTC day in hindsight** within the segment
  (feasible policy class: one item for everyone that day). The in-round taste oracle is also shown; it is not reachable
  without in-round feedback.
- Ceiling is floored at ours. Same LB yardstick for ours and the ceiling.

## Ranked by points lost (r2-weighted). Main frame first, the other frame in brackets.
| # | segment | r2 share % | frame | rows | our on-slate % | ours (SE) | ceiling | pts lost r2-w | [other frame: ours / ceil / pts] |
|---|---|---|---|---|---|---|---|---|---|
| 1 | warm, our pick offered by rivals only sometimes (0 < f <= 0.5) | 13.2 | T=3 | 947 | 21.9 | 13.9 (1.5) | 27.7 | **1.81** | T=1: 13.7 / 39.4 / 3.40 |
| 2 | warm, tied top count (incl. all-ones ties) | 21.1 | T=3 | 2,297 | 83.5 | 30.9 (1.3) | 36.5 | **1.18** | T=1: 35.5 / 48.2 / 2.67 |
| 3 | staleness: rows 1-3 days after history end vs day 0 (T=1 frame) | ~60 | T=1 | 18,383 | 94.3 | 45.0-47.2 vs 48.2 at 0 d | ceiling flat 53.9-54.4 | **~1.1** (staleness-only part) | gap to ceiling at day 0 already 7.1 |
| 4 | warm clear favourite (unique top count, >= 2 clicks) | 59.4 | T=3 | 9,731 | 96.5 | 57.9 (0.7) | 59.0 | **0.66** | T=1: 54.1 / 58.9 / 2.89 |
| 5 | history, never clicked | 2.8 | r1 T=0 | 83 | 100 | 34.9 (9.4) | 45.8 (item/day) | 0.30 | T=3 (n=59): 15.3 / 32.2 / 0.47 |
| 6 | history, all past clicks expired | 1.7 | r1 T=0 | 19 | 100 | 36.8 (20) | 47.4 (item/day) | 0.18 (noise) | T=3 n=1 |
| 7 | warm 1-click user (exactly one history click) | 1.7 | T=3 | 93 | 46.2 | 17.2 (4.6) | 24.7 | 0.13 | T=1: 54.9 / 57.4 / 0.04 |
| 8 | cold / new user (no history) | 13.4 | r1 T=0 | 3,976 | 100 | 41.55 (1.5) | 41.55 (item/day) | **0.00** | in-round taste oracle 56.5 (unreachable) |
| — | pick expires < 1 d / 1-3 d / >= 3 d | 20.0 / 33.3 / 28.8 | T=3 | 6,117 / 6,004 / 0 | 93.4 / 93.9 | 52.7 / 52.2 | 55.0 / 54.4 | 0.46 / 0.74 | T=1: 46.9 / 46.4 / 48.8 — no expiry-specific loss |
| — | rivals agree with our pick (f > 0.5) vs never offered it | 45.4 / 23.6 | T=3 | 8,215 / 2,959 | 99.9 / 99.2 | 56.0 / 55.0 | 57.4 / 55.5 | 0.64 / 0.14 | T=1: 49.9 vs 46.2 |
Rows 1-8 cover different cuts: the mutually exclusive history segments are 2, 4, 5, 6, 7, 8 (sum ~2.5 points at T=3,
~8.6 at T=1). Row 1 and the last two rows cut across them; row 3 is a time cut.

## Reading (plain)
1. **Row 1 is mostly a yardstick artefact, not a real loss.** f excludes our own round-1 offer, so "0 < f <= 0.5" are items
   rivals offered on a minority of the user's slates; on the round-1 slate our pick is missing 78 % of the time (our r1
   offer was a different item in 97 % of these rows) and LB counts that as a loss. In a real round our pick is on the
   slate. Valued with the calibrated estimate (off-slate = 0.91 x model p) this segment is ~60.5 at T=3 / 60.0 at T=1,
   i.e. at or above the taste ceiling. Its real-round value is unmeasured until round-2 labels exist; 13 % of round-2
   rows sit here (5.8 % clear-favourite, 6.4 % tied, 1.0 % 1-click). Treat as "unknown, probably fine".
2. **Tied top counts are the largest real loss.** 21 % of round-2 rows. Ours 30.9 vs anchor 27.5 at T=3 (the round-3
   tie rules already recover +3.4 here: that is where the round-3 gain comes from) but still 5.6 below the taste
   ceiling at T=3, 12.7 at T=1. The click among tied items is the place where in-round taste matters.
3. **Staleness costs ~1 point per round** (T=1 frame, LB by days after history end: 48.2 / 47.2 / 45.0 / 46.8; SE ~0.8
   each, so the shape is noisy) while the taste ceiling stays at ~54. A real round is 5 days stale at the end; the T=3/T=4
   splits only see 0-2 days, so they flatter every policy by ~1-2 points.
4. **Clear favourites are near the ceiling at T=3** (57.9 vs 59.0) but far from it at T=1 (54.1 vs 58.9): with short
   history, the "favourite" is often not the in-round favourite.
5. **Cold users are at the feasible ceiling** (our r1 cold lane 41.55 = best single item per day in hindsight 41.55,
   same as the earlier 41.5 finding). Only in-round feedback (unavailable) would lift them.
6. **No expiry effect**: picks expiring within a day score the same as others (52.7 vs 52.2 at T=3).
7. **The round-3 rival switch is split-dependent**: r3 vs anchor dLB at T=1/2/3/4 = -0.05 / +0.65 / +0.76 / +0.31,
   while tie_decay alone (no rival switch) = +0.26 / +0.68 / +0.54 / +0.21. The rival switch adds -0.31 / -0.03 / +0.22 /
   +0.10: it only helps with >= 3 days of pooled history (round 3 has ~10 days, so fine).

## Segment shares, real round-2 input (75,000 rows)
| segment | rows | % |
|---|---|---|
| warm clear favourite | 44,534 | 59.4 |
| warm tied top count | 15,830 | 21.1 |
| cold (no history) | 10,020 | 13.4 |
| history, never clicked | 2,070 | 2.8 |
| history, clicks all expired | 1,300 | 1.7 |
| warm 1-click user | 1,246 | 1.7 |
By rivals' share f of our pick: f > 0.5 45.4 %, never 23.6 %, sometimes 13.2 %, no warm pick 17.9 %.
By pick expiry: < 1 d 20.0 %, 1-3 d 33.3 %, >= 3 d 28.8 %. Rows by round day 0-4: ~20 % each.
Note: "tied" includes users whose top count is 1 with several items (all-ones ties); the earlier ceiling agent's
"top = 1" bucket (17.8 %) is mostly inside my "tied" row.

## Files
errmap.py (builds everything), errmap_out.txt (full table), errmap_extra.txt (anchor / calibrated EST per segment),
errmap_tables.csv / .pkl, rows_seg_T1.0.pkl, rows_seg_T3.0.pkl, rows_r1_T0.pkl, rows_r2in.pkl (per-row tables).
