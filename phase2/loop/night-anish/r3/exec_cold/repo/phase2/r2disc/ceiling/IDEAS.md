# THE CEILING AND THE GAME — findings (14 Nov, written ~16:30 Dublin)

Scripts (all in this folder; shared data read-only; history is frozen at T; a test row's own outcome is never used):
`rows.py` (per-row table, T=0/2/3/4) -> `an1.py` (segment decomposition), `an2.py` (ceilings, slate composition, F/R/F2),
`an3.py` (noise ceiling, n_on scenarios, round-2 projection), `rules.py` (new-angle rules vs shipped, bootstrap),
`cons.py` / `hot.py` / `hot2.py` / `hot3.py` (consensus and hot items), `fat.py` (exposure fatigue), `r2count.py` (round-2 applicability).

Notation: F = shipped pick (most-clicked valid past item, tie -> most recent), R = most recent, F2 = second most-clicked,
n_on = number of the user's valid past-clicked items on the slate, LB = lower bound (off-slate = loss), os = on-slate score.
All scores are on clicked rows.

## 0. Headline
1. **The ~70 "limit" is not reachable by a better pick on round-1-like slates.** The shipped rule (LB 53.6, os 57.6 at T=4)
   is within a few points of the noise ceiling (~57-62) for slates like round 1. What sets the level in round 2 is how many
   of the user's past clicks RIVALS put on the slate: P(F wins | F on slate) = 75 / 62 / 55 / 44 / 40 % for n_on = 1/2/3/4/5
   (reweighted to a fixed user mix). 70 needs n_on close to 1; if rivals spread over several past clicks, everyone drops to 40-50.
2. **The game does not change our pick.** F beats R and F2 in every slate configuration tested, including when all three are
   on the slate (F 43.8 %, F2 24.0 %, R 21.1 %, n=847). Keep F.
3. **One new, testable angle (Idea 1, est. +1 to +2 points, NOT provable on the lower bound):** for users whose best past
   item was clicked only once (or who have history but no valid past click), a specific "hot" consensus item the user has
   never been shown wins 52 % when on the slate vs 30 % for F (difference +27.3 points, user-bootstrap SE 3.6, 411 rows).

## 1. Ceiling reconstruction (emulated round 2)
| T (history = pre-round + R1 days < T) | shipped on-slate | os | LB | most-recent LB | know-the-slate (top-count item that IS on the slate) | oracle among valid past clicks | oracle past click or previously shown | oracle among valid items |
|---|---|---|---|---|---|---|---|---|
| 0 (real round 1) | 92.0 | 38.9 | 35.8 | 35.7 | 33.2 | 61.8 | 62.0 | 100 |
| 2 | 92.6 | 53.0 | 49.1 | 44.9 | 51.5 | 80.7 | 88.5 | 100 |
| 4 | 93.1 | 57.6 | 53.6 | 44.2 | 55.7 | 83.0 | 89.1 | 100 |

- First-test-day LB by history length: T=0 34.2, T=2 48.9, T=3 50.9, T=4 53.6 (still rising ~2.5 per day; round 2 has 5 days).
- No decay inside the window: T=2 by test day 48.9 / 48.5 / 49.9. A frozen rule holds for 3 days.
- The oracles know the click. The a-priori ceiling is far lower because the choice is stochastic:
  - same user, identical slate, consecutive clicked rows: the SAME item is clicked only 52-54 % of the time (4,645 pairs at T=0).
  - groups with >= 3 clicked rows on an identical slate: pair agreement (sum of p^2) 54-56 %, so the best item's true
    probability is between ~55 and ~74; a leave-one-out modal pick (uses the user's other in-window clicks on that same
    slate) scores 57 % (T=0: 6,834 rows; T=2: 492 rows, where shipped scores 47.8).
  - hindsight best static item per user: 64.2 (T=0, 5 days), 66.8 (T=2) — upward biased, an upper bound for any static rule.
  - so a realistic a-priori ceiling on round-1-like slates is ~57-62; 64-67 is the hard upper bound for static picks.
- Knowing the slate is worth only +2.1 (55.7 vs 53.6): on-slate share is not where the points are.

### Decomposition at T=4 (6,083 clicked rows)
| segment | share of clicked rows | click rate | pick on slate | os | LB | oracle past click | gap to past-click oracle (pts) | gap to 100 (pts) |
|---|---|---|---|---|---|---|---|---|
| warm, top count >= 3 | 83.1 | 51.0 | 97.1 | 60.5 | 58.8 | 87.2 | 23.7 | 34.3 |
| warm, top count = 2 | 12.0 | 26.6 | 80.3 | 39.9 | 32.1 | 69.3 | 4.5 | 8.2 |
| warm, top count = 1 | 4.6 | 15.4 | 53.2 | 33.8 | 18.0 | 46.8 | 1.3 | 3.7 |
| history, never clicked / past click expired (lane A) | 0.3 | 3-6 | 100 | 17.6 | 17.6 | 0 | 0 | 0.2 |
| brand new (only exists at T=0: 12.6 % of clicked rows, lane A) | — | 28.3 | 100 | 41.5 | 41.5 | 0 | 0 | 7.4 (at T=0) |

- By top click count (LB): 1: 18.0, 2: 32.1, 3: 42.2, 4: 48.4, 5: 55.4, 6: 62.5, 7: 71.5, 8+: 80.2.
- By slate size (LB): 3: 55.1, 4: 57.4, 5: 52.7, 6: 56.3, 7: 49.4, 8+: 43.5 (click rate rises from 18 % to 69 % with size).
- By time since last click (LB): under 1 day 52-57, 1-2 d 54.4, 2-3 d 46.7, 3-5 d 41.2, over 5 d 34.1 (low-activity users, 13 % of rows).
- By n_on (os): 1: 75.1, 2: 63.6, 3: 56.7, 4: 45.1, 5+: 37.4.
- Winner's rank by click count: 1st 53.5 %, 2nd 15.2 %, 3rd 6.1 %, 4th or lower 8.1 %, not a past click 17.0 %.
- By day of round: T=0 (pre-round history only) LB 34.2 / 34.2 / 34.8 / 36.9 / 39.1 for days 0-4; T=2 flat (above).

### Projected round-2 mix (real round-2 x_pred + full feedback; T=4 click rate and LB per bucket; `an3.py` section D)
| bucket | share of rows | est. share of clicked rows | LB | points | gap to past-click oracle | gap to 100 |
|---|---|---|---|---|---|---|
| brand new | 13.4 | 9.9 | 41.5 | 4.1 | 0 | 5.8 |
| history, no valid past click | 4.5 | 0.5 | 17.6 | 0.1 | 0 | 0.4 |
| top = 1 | 17.8 | 7.2 | 18.0 | 1.3 | 2.1 | 5.9 |
| top = 2 | 12.7 | 8.9 | 32.1 | 2.8 | 3.3 | 6.0 |
| top = 3-4 | 21.6 | 23.2 | 42-48 | 10.5 | 8.8 | 12.7 |
| top = 5-7 | 17.5 | 25.9 | 55-72 | 16.2 | 6.7 | 9.7 |
| top >= 8 | 12.5 | 24.5 | 80.2 | 19.6 | 3.3 | 4.9 |
| **total** | 100 | 100 | | **54.7** | 24.1 (oracle 78.8) | 45.3 |

Where the next 5-10 points plausibly are:
- (a) NOT in our rule for warm users with >= 3 clicks: the 18.8 points of oracle gap there are the user picking their 2nd/3rd
  favourite, which the repeat-slate test shows is noise.
- (b) Rivals thinning the slates: outside our control, worth up to +10-15 for everyone who offers F.
- (c) Top-1 and no-valid-click rows (~7.7 % of clicked rows, LB 18 %): Idea 1.
- (d) Brand-new users (9.9 % of clicked rows at 41.5 %): section 3 shows no evidence that another cold pick is better.

## 2. The game
Round-1 slates as evidence of rival behaviour (`an2.py` section B, `cons.py`):
- 4.74 entries per row. 36.0 % of entries are one of the user's pre-round clicks; 63.5 % are items never shown to the user before.
- 17 consensus items (each on >= 1,000 users' slates) take 62.1 % of all slate entries; two items are on EVERY row
  (`...87e0d5`, which is also our lane-A cold pick, and `...78e6cd`). Only 3,133 distinct items ever appeared on a slate.
- The user's most recent valid past click was on 89.4 % of slates, the 2nd most recent on 47.7 %, 3rd 35.3 %, 6th 20.3 %.
  Pre-round click counts are almost all 1, so most-recent = most-clicked on 99 % of round-1 rows: round 1 cannot tell which
  of the two rivals used.
- Offers are mostly static per user (an item on a slate is on the user's next slate 80.7 % of the time), but some rival
  offers depend on time (`...b34042`: 238 -> 700 -> 1,496 -> 1,838 users per day).

Round-2 model: rivals re-offer {most recent, most clicked, second most clicked} plus the same consensus items. Then n_on is
2-3 on most rows (F = R on 70.6 % of rows with >= 2 past items). Tests on T=4 rows that already look like that:
- F and R differ, both on slate (n=878): F wins 44.3 %, R 20.5 %.
- F and F2 both on slate (n=3,690): F 51.8 %, F2 22.1 %. By count lead of F over F2: tie 35.3 vs 31.8, +1 39.9 vs 26.5,
  +2 47.1 vs 23.7, +4 or more 71.3 vs 12.7.
- F, F2 and R all on slate, R != F (n=847): F 43.8 %, F2 24.0 %, R 21.1 %.
- F wins less when F2 is also on the slate (top count 5: 66.8 % -> 50.5 %): strong alternatives take share. So the real
  round-2 on-slate score will be BELOW the emulated 57.5 if rivals add past clicks, and above it only if slates collapse onto F.
- Score = P(clicked == ours) and duplicates cost nothing, so offering F2 or R "to add an option" only pays if that item wins
  more often than F. It never does. Best pick unchanged: F.

Scenario read-out for warm rows, P(F wins | on slate), fixed user mix: n_on=1 75.4, 2 62.0, 3 55.3, 4 44.1, 5 40.3.

## 3. How the simulator picks (new facts)
- **Exposure without a click kills an item** (`fat.py`). The two always-on items, brand-new users, share of clicked slates
  won by number of prior shows without a click: 0: 48.7 %, 1: 23.9 %, 2: 17.0 %, 3: 11.0 %, 8+: 7.8 %. Same shape for users
  with history (14.5 % -> 2.7 %) and for all other items (12.6 % -> 2.2 %). Part taste selection, part fatigue; either way
  a never-clicked, often-shown item is a dead pick for that user.
- **Click rate depends on the slate**: 6 % with no past click on the slate, 27 % with one, 69 % with five. Brand-new users
  click on 58 % of their first rows and 13 % after 8 rows.
- **Non-past winners are concentrated**: at T=4 the 17 % of wins that are not a past click go to 34 items (top 10 = 79 %),
  all consensus items valid for the whole round.
- **Brand-new users see slates of 2-3 items** (mean 2.76): `...87e0d5` wins 41.5 % (lane A offers it to all of them),
  `...78e6cd` wins 37.7 %. Pre-round logged click rate (3-item slates): 78e6cd 0.339 (n=62), 87e0d5 0.269 (n=93), within
  noise. Lane A by day: 45 / 39 / 39 / 45 / 36. Nothing here says a different cold pick gains.
- **Two items are hot at first exposure**: `itm_ec1704e050af0e1a5138d716efb34042` wins 28.6 % of clicked slates the first
  time a user sees it (n=2,251; 27-30 % on each of the 5 days while its coverage grew 8x, so not a targeting artefact) and
  `itm_80aaf0d0c7b07f6e4f37baa26c3e94ad` 32.1 % (n=433). Other never-shown items average 12.6 %. Their win rate rises as
  the user's history gets weaker and the slate smaller (b34042: 64.6 % on 3-item slates, 19.1 % on 7-item slates).

## 4. Ranked ideas

### Idea 1 — hot fresh item for weak-history rows (est. +1 to +2; the lower bound cannot credit it)
Rule (inside predict(), one pass over feedback, O(rows)):
- `shown[u]` = every item ever displayed to u in the cumulative feedback.
- `H(u, t)` = first of [`itm_80aaf0d0c7b07f6e4f37baa26c3e94ad` (valid to the end of round 2),
  `itm_ec1704e050af0e1a5138d716efb34042` (valid until 1737148114 = day 3.88 of round 2)] that is valid at t and NOT in `shown[u]`.
- If the user has feedback history AND (no valid past click OR the top valid past item has exactly 1 click) AND H exists -> offer H.
- Otherwise unchanged (F; brand-new users keep lane A).

Applies to 18.5 % of round-2 rows (14.8 % top-1 + 3.8 % no valid click; 3e94ad on 18.0 %, b34042 on 0.5 %), about 7-8 % of clicked rows.

Evidence (`hot3.py`: history frozen at T=2/3/4 pooled, H chosen from history only by first-exposure win rate, users never
shown H before T, clicked test rows):
| top count | rows | rows with H on slate | H wins when on slate | F on-slate score | F LB on the same rows |
|---|---|---|---|---|---|
| 0 (no valid past click, lane A) | 170 | 60 | 85.0 | 19.4 | 8.3 |
| 1 | 2,045 | 351 | 51.6 | 30.1 | 17.1 |
| 2 | 6,129 | 942 | 30.8 | 42.3 | 27.4 |
| 3 | 6,400 | 994 | 24.6 | 49.6 | 37.9 |

- Top <= 1: H_os − F_os = **+27.3 points (user-bootstrap SE 3.6)**. Holds on each split: T=2 45.7 vs 32.3 (n=267),
  T=3 66.2 vs 20.1 (n=71), T=4 92.3 vs 4.5 (n=13).
- Top = 2: −11.5 (SE 2.6); top = 3: −25.0 (SE 2.2). Do NOT extend beyond 1 click.

Honest caveats:
1. H is on the slate on only 17 % of those rows, so the lower bound goes DOWN (variant `top1->G` in `rules.py`: dLB −0.68 ± 0.14
   at T=3, −0.38 ± 0.15 at T=4). The gain is exact only on rows where a rival already offered H; off-slate it is an extrapolation.
2. In round 2 the rule runs almost entirely on `...3e94ad` (b34042 was already shown to 4,497 of 5,000 round-1 users). Its own
   first-exposure evidence is thinner: top-1 56.0 % (n=50), no valid click 90.9 % (n=11), all users 32.1 % (n=433), and it
   was shown to only 1,019 users, so targeting by the rival that offered it cannot be excluded.
3. Users already shown H without clicking are excluded on purpose (22 % after 1 show, 6 % after 3).

Expected value: 7.2 % x (45-55 % − 30 %) + 0.5 % x 60 % = +1.4 to +2.1 points; if H is only average-hot for these users
(28 %), about 0. Downside is small because F scores only 18-34 % on those rows.

### Idea 2 — keep F under every rival model (confirmation, no change)
Alternatives vs shipped (`rules.py`, dLB ± user-bootstrap SE at T=3 / T=4):
| rule | T=3 | T=4 |
|---|---|---|
| tie-break by global win rate | −0.34 ± 0.26 | +0.15 ± 0.27 |
| tie-break by slate coverage | −0.44 ± 0.25 | −0.41 ± 0.29 |
| count + 10 x global win rate | −0.92 ± 0.32 | −0.51 ± 0.32 |
| top-1 -> lane A | −0.14 ± 0.16 | −0.12 ± 0.13 |
| top <= 2 -> best consensus item | −6.39 ± 0.35 | −3.72 ± 0.33 |

None beats shipped.

### Idea 3 — expectation setting, not a rule
Projected round-2 LB 54.7 on round-1-like slates; 40-50 if rivals flood slates with past clicks; 60+ only if they converge on F.
The ranking will be decided by the ~25 % of clicked rows with top count <= 2 or no history, where teams' picks actually differ.
