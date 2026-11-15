# Daredevil2 (fresh eyes), round-3 bomb hunt: honest all-negative, plus two calibration facts

All numbers: exact replay on round-2 labels (33,934 clicked x_pred rows; a pick not on the labelled slate scores 0),
paired against PR #151 config `{"reoffer_recent":2,"tie_decay":0,"warm_rule":"missdecay","new_user_item":"prev_round"}`,
user-bootstrap SE (300), halves = md5(user) % 2. Two scales: `real` = realised (clicked rows equal weight) and
`ipw` = clicked rows weighted by 1 / P(click | row) (cross-fitted LightGBM propensity, AUC 0.72), an estimate of the
official all-rows scale.
Caveat: my replay of #151 has no lane-A model file (no model_meta.json in C:/ta/r3build/venue/solution), so the 3,370
known-user rows without a valid past click use the fallback: baseline here 50.38 instead of 50.74. Those rows are the
same in every comparison below, so paired differences are unaffected.

## What game this is (from the labels)
- Pooled slate mean size is 3.04, and 14,650 rows (19.5 %) have ONE item: every team offered the same thing, so every
  team scores 100 there whether or not there is a click. Official counts all 75,000 rows; realised only clicked ones, and
  size-1 rows are 13.8 % of clicked rows. This is why official (48.53) > realised (42.40). Slate-size reweighting alone
  gives 47.0, IPW 46.85 (recovers 4.45 of the 6.13 gap; the rest is unmodelled row heterogeneity).
- #151 equals the single slate item on 99.98 % of size-1 rows (clicked and unclicked) and is on the labelled slate on
  99.8 % of warm rows: missdecay only ever moves us between items rivals also offer. No hidden official-scale loss.
- Segment map (rows share of official / #151 realised hit): pre+game users 64 % / 54.2; game-born (no pre-round
  history) warm 11.6 % / 50.9; new 13.4 % / 48.7; pre-only (absent in round 1) 6.3 % / 35.0; no valid past click 4.5 %.
- Game-born users are novelty-driven: on day 0 three never-seen rival items take 20 / 17 / 18 % of their clicks (pre
  users: 3-5 % each), fading to ~9 % by day 4. New users click near-uniformly over the 4 slate items on day 0
  (377/341/289/249) then lock in: hit by row index 0.27 -> 0.74. Items differ in staying power, not first-exposure pull.
- No decision flips between the two scales. Scale notes: #151 vs submitted +7.98 (0.51) real / +8.58 (0.59) ipw;
  warm_early_h 36: +0.47 (0.11) real, halves +0.47/+0.47; ipw +0.36 (0.10), halves +0.29/+0.42 (replicates).
  No-valid-click rows carry 4.3 % of ipw weight vs 2.25 % of clicked rows: alt_hits is worth ~1.9x its realised +0.15.

## Hypotheses (ranked by expected official points; none passes the bar)
| # | mechanism | real all (SE) | halves 0 / 1 | ipw all (SE) | control | verdict |
|---|---|---|---|---|---|---|
| H2 | game-born user with weak favourite, day 0: offer a fresh never-shown hit (3e94ad) instead of the past click; total clicks <= 5 | -0.10 (0.07) | -0.10 / -0.10 | -0.11 (0.07) | same switch on random warm users -0.72 (0.06), on pre users -0.72 (0.07) | dead: favourite 25-35 % vs hit 21-27 %, parity at best. Wider gates worse: <=5 clicks all days -1.72 (0.25); all game-born day 0 -0.47 (0.09) |
| H1 | new users: skip the top item that expires mid-round, offer the round-long hit from row 0 | -0.08 (0.13) | -0.05 / -0.11 | -0.08 (0.10) | other hit (3e94ad) throughout -3.10 (0.36) | dead (noise); prev_round is at the single-item level |
| H3 | official weights low-activity users more: plain most-clicked for users with historical click rate <= 0.1 / 0.2 / 0.3 | -0.17 (0.07) / -1.43 (0.23) / -2.69 (0.30) | all negative | -0.16 / -1.44 / -2.50 | - | dead: missdecay beats most-clicked in every activity bin, both scales |
| H4 | pre-only users (35 % hit, 95.5 % of their clicks are past clicks): another ranker (ratio k4, missdecay grid, tie_decay) | 0.00 | 0.00 / 0.00 | 0.00 | - | no lever: all rankers pick the same item (0-23 rows change). Same state as all of round 1 (mode-2 34.96 there) |
| H5 | activity-gated / official-scale re-tune of missdecay (m0.05 d0.05, m0.3 d0.2, m0 d0.1, m0.1 d0) | -1.47 (0.23) / -0.67 (0.33) / -2.48 (0.28) / -0.19 (0.16) | all negative | (m2: -3.69 (0.34) vs -4.21 real) | - | dead, agrees with the grid already in DEAD |

Worst case if any were shipped: H2 wide gate -1.7..-3.4; none recommended.

## Round-4-only bets (not measurable on round 2)
- Fresh-item rotation for game-born users with no valid past click (each row a different never-shown item, including
  mid-round new items nobody offers): first exposures won 36 % / 32 % of this segment's day-0 clicks vs 13 % by day 4
  for a repeated item. Segment ~3.5 % of rows; plausible +0.1..+0.3 official, downside ~-0.1 (alt_hits already takes
  the first two exposures). Whether a non-hit unseen item pulls like the hits is untested: three unrelated items pulling
  alike (20/17/18 %) is the only evidence.
- Nothing else: exploration in round 3 is public (pooled feedback goes to every team), so it buys no private edge.

## Files
Scripts: prep.py, explore.py, ex2.py, ex3.py, ipw.py (propensity), lib.py (paired/bootstrap), t1-t5.py, tests.py (the table).
Data copies and prediction CSVs were deleted from this folder after the run (it sits inside the git tree); rerun
order: stage r2in + labels, runpred.py per config, prep.py, explore.py, ipw.py, tests.py.
