# AREAS_NEW (reframe agent R, 15 Nov ~03:20). Round-2 labels, known users' warm rows; r3 anchor 50.74.
Scripts: R/lib.py (exact missdecay re-implementation: 100.00 % agreement with p_miss on 61,612 warm rows), R/p1.py .. p6.py.
Diffs are realised pts over all clicked rows (off-slate pick = loss), SE = user cluster, halves = md5(user_id)%2.
HYB = C's pass (m0.2 d0.1 before 36 h, r3 after) = +0.47 (0.10) here, same as C. "Corrected" = off-slate picks valued by an
out-of-fold model q(click | candidate on slate) instead of 0 (see area 1). **Nothing clears the probe bar on the realised scale as an increment over HYB.**

| # | area | probe (best variant) | vs r3 | vs HYB | bar |
|---|---|---|---|---|---|
| 1 | Off-slate bias in our scoring; day-0 de-weighting of previous-round clicks | game clicks x0.5, m0.15, first 24 h | n/a | realised 0.00 (0.09); corrected +0.28 (0.08), z 3.5, halves +0.26/+0.31 | FAIL realised, clears only on the model-corrected scale |
| 2 | Fatigue as recovery in time (misses decay with time since the miss) | tau 2 d, mf 0.2, used 36-96 h | +0.61 (0.17) full-round variant tau2 mf0.4 | realised +0.13 (0.06), z 2.1, halves +0.06/+0.20; corrected +0.16 (0.06) | FAIL (below +0.2); 6 variants |
| 3 | Which misses count (no-click rows vs lost-to-another-item) | mc 0.05, mn 0.2, since = no-click displays | +0.43 (0.21), z 2.0, halves +0.39/+0.47, days +1.24 +0.15 +0.33 +0.03 +0.10 | not run | FAIL (best of 24; day 0 driven, overlaps HYB) |
| 4 | Round clock vs user's k-th row vs user's own clock | k<2..8, user-clock<12..48 h | k: +0.28..+0.41; user-clock +0.34..+0.50; clock<36 h +0.47 | <= 0 | FAIL: the round clock is the variable |
| 5 | Recency / carry-over of the lock item; hour-of-day | last click, age decay, game weight >1, hour match | -8.40 (0.48); -0.28..-1.56; -0.69..-1.94 | hour match -0.46 (0.13) | FAIL -> add to DEAD |

## 1. Off-slate bias + previous-round clicks on day 0 (R/p5.py, p6.py)
- Mechanism: every replay scores an off-slate pick as 0, but if we offered it, it would be on the slate. A candidate's on-slate share
  rises with its round-1 game clicks: 0.32 (0 game clicks) -> 0.49 -> 0.66 -> 0.80 -> 0.91 -> 0.98 (5+). So the replay favours whatever
  rivals already offer, and every knob chosen on it (m, d, the grid in DEAD) inherits that. Changed picks of the variants below are on the slate only 68-72 %.
- Model q: LightGBM on on-slate candidates of clicked rows, 2-fold by user half, calibrated (deciles within 0.04; mean 0.379 vs 0.377).
  r3 level moves 50.74 -> 50.79 (its picks are on-slate 99.8 %), so the correction only affects alternatives.
- Day 0 on the corrected scale (pts on day-0 rows): m0.2 +1.88; game clicks x0.5 +2.47; x0.5 with m0.2 +3.05; argmax q +3.22. After day 1 all turn negative.
- Increment over HYB: x0.5 m0.15 <24 h realised 0.00 (0.09), corrected +0.28 (0.08); x0.7 m0.2 <36 h -0.07 (0.10) / +0.26 (0.10); 15 variants tried.
- Reading: on day 0 the previous round's in-round counts overstate the item (lock-in decays at the round start); pre-game-log clicks are worth
  about 2x a game click there. Caveat: q for off-slate items assumes rivals' not offering them carries no extra information. Untested.
- Next (cheap, decisive): validate q on rows where the item is on the slate only because WE offered it in round 2 (r2ad pick differs from every
  other plausible offer; or use round 1 where our picks were often unique). If q holds, test "x0.5 on game clicks, first 24 h" on round-3 labels at 13:00 before round 4.
## 2. Fatigue recovers with time (R/p3.py, p6.py)
- Score numerator c - 0.1*misses - mf*sum(exp(-(t_row - t_miss)/tau)). One continuous rule reproduces the day-0 step: tau2 mf0.4 full round +0.61 (0.17),
  days +1.77 +0.44 +0.37 +0.11 -0.10. On top of HYB only +0.13 (0.06). Worth it as a cliff-free replacement of the 36 h step (no X to tune), not as a new gain.
## 3. Which misses count (R/p2.py)
- Penalising only lost-to-another-item misses: -1.24 .. -1.82 (z -6..-7). Only no-click misses (0.2): +0.19 (0.21). Fatigue is exposure without any click.
## 4. Round clock (R/p1.py)
- x_pred: 15 rows/user, median gap 5.4 h, first row median 5.5 h (99 % by 30 h). Within clock 12-24 h the gain per changed row rises with k
  (k 0-1 +0.10, k 2-3 +0.16, k 4-5 +0.36), so rows-so-far does not explain it. Keep the clock rule.
## 5. Facts for round 3 (R/p4.py)
- Round-1 game history already has 58.5 % in-round repeats (pre-game log 0.2 %, round 2 70.7 %). The round-2 test therefore already ran on locked-in history,
  so the missdecay rule is less round-2-specific than feared.
- P(click | on slate) is flat at ~0.30 for 1-3 game clicks and 0.66-0.77 for 5+: a strong lock survives the round break, weak repeats do not.
  Capping game counts fails (cap3 -0.34, cap2 -1.65, cap1 -7.23).
- Known users' first in-round click: r3 pick 50.9 %, last history click 40.4 %, top game count 45.5 %, top log count 40.2 %; 15.6 % is not a valid past click (15.0 % day 0 -> 11 % day 4).
