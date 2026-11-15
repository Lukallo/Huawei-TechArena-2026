# ERRORMAP_R2: round-3 config (#151) on the round-2 labels, official scale (Robin, loop round 3)
Policy p_r3 = {"reoffer_recent": 2, "tie_decay": 0, "warm_rule": "missdecay", "new_user_item": "prev_round"}, no alt_hits.
- Official scale = mean over all 75,000 rows of q[pick], where q is the modelled P(chosen | slate, click). Realised =
  share of clicked rows won.
- Points lost = row share x (feasible ceiling - ours) on the 0-100 official scale.
- Whole round: ours 55.17. Feasible ceiling 62.46. Best item on every slate 71.56.

## How the ceilings are built
- **Warm rows: feasible = one past-clicked item per user, chosen in hindsight** as the one that maximises the user's
  summed q over the round. On rows where that item is not valid, the r3 pick is kept. This is the best any
  "constant re-offer per user" rule could do. It uses the round's labels to choose, so it is an upper bound for that
  class, not a reachable number.
- **No-history rows (new, seen-never-clicked, all-expired): feasible = one item per (segment, UTC day)**, chosen in
  hindsight. It scores q = 0 where that item is invalid.
- Also shown: row_past (best valid past click per row, an oracle) and slate_max (best item on the slate, an oracle).

## Ranked by points lost (history segments are mutually exclusive)
| # | segment | rows | row % | click % | realised | ours (official) | SE | feasible | row_past | slate_max | pts lost |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | warm clear favourite | 42,772 | 57.0 | 58.2 | 56.9 | 64.37 | 0.9 | 71.63 | 73.7 | 75.5 | **4.14** |
| 2 | warm 1-click (top valid count = 1) | 13,335 | 17.8 | 19.2 | 42.6 | 47.44 | 1.6 | 59.47 | 61.3 | 67.6 | **2.14** |
| 3 | warm tie (top count >= 2, tied) | 5,503 | 7.3 | 8.9 | 39.4 | 44.97 | 2.8 | 57.46 | 59.8 | 62.1 | **0.92** |
| 4 | all clicks expired | 1,300 | 1.7 | 0.8 | 13.1 | 21.25 | 2.4 | 24.83 (item/day) | - | 58.1 | 0.06 |
| 5 | seen, never clicked | 2,070 | 2.8 | 1.5 | 17.5 | 20.24 | 2.1 | 21.85 (item/day) | - | 56.9 | 0.04 |
| 6 | new user | 10,020 | 13.4 | 11.5 | 48.7 | 43.42 | 2.0 | 43.27 (item/day) | - | 70.1 | -0.02 (at ceiling) |
Sum of feasible losses: 7.3 points. The no-history segments are at their feasible ceiling; the
headroom left there is only to slate_max (new users 3.6, never-clicked 1.0, expired 0.6), which needs
per-user information we do not have.

## Cross cuts (feasible mixes the two ceilings row by row)
| cut | rows % | ours | feasible | pts lost | slate_max gap |
|---|---|---|---|---|---|
| one-item slate (field consensus) | 19.5 | 99.99 | 99.71 | 0 | 0 |
| slate >= 2 | 80.5 | 44.29 | 53.41 | 7.34 | 16.4 |
| first 36 h / after | 30.2 / 69.8 | 51.96 / 56.56 | 58.73 / 64.07 | 2.05 / 5.24 | |
| day 0 / 1 / 2 / 3 / 4 | ~20 each | 50.9 / 54.8 / 55.5 / 56.6 / 58.1 | 57.7 / 61.9 / 63.3 / 64.3 / 65.2 | 1.36 / 1.41 / 1.56 / 1.53 / 1.43 | |
| r3 pick = r2ad pick / differs | 65.5 / 34.5 | 62.22 / 41.78 | 69.56 / 48.98 | 4.80 / 2.48 | |

## Reading (plain)
1. **All of the feasible loss is in warm rows: 7.2 of 7.3 points.** Most of it is the choice of WHICH past click to
   re-offer to clear-favourite users (4.1 points: 64.4 vs 71.6). The constant hindsight item beats the
   missdecay pick by 7 points of q there.
2. **1-click users are second (2.1 points, 17.8 % of rows):** 47.4 vs 59.5. The choice between several once-clicked
   items is where missdecay has least to go on.
3. **Ties are small** (0.9 points) once missdecay is on.
4. **No-history rows are at the feasible ceiling.** new_user_item already takes the best single item per day.
5. **No staleness signal in the gap**: points lost are flat across days, about 1.4-1.6 a day. Early rows score lower in
   absolute terms, but so does their ceiling. warm_early_h (+0.14 official) is acting on a gap of 6.8 per row in the first 36 h.
6. The q model uses the user's later events (leave-this-event-out), so the warm hindsight ceilings are optimistic.
   Read them as the size of the opportunity, not as a target.
Files: errmap_r2.py, errmap_r2.csv, errmap_r2_out.txt, ceil_r2.pkl.
