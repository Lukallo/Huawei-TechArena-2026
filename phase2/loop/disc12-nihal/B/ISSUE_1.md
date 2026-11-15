[bomb] Round 4 has game history: ship missdecay (cand MDE/MD) + clicks cold, not r3c defaults - and do NOT let round-3 labels pick the warm rule

## Claim
On the only analogue of round 4 we have (round-2 input = round-1 logging + round-1 pooled game slates -> round-2 pooled
slates/clicks, blind, nothing fitted by me), the real `r4fast/solution.py` scores:

| config (real `_picks`, 33,932 clicked round-2 slates) | on-slate | win given on | share, off-slate = 0 (lower bound) | warm rows | cold rows |
|---|---|---|---|---|---|
| r3c shipped defaults (most recent click + burnt skip, cold = lift) | 0.742 | 0.490 | 0.3634 +- 0.0060 | 0.417 | 0.000 |
| cand L1B (same warm rule, cold = clicks) | 0.871 | 0.486 | 0.4229 | 0.419 | 0.452 |
| cand L1 | 0.892 | 0.475 | 0.4234 | 0.419 | 0.452 |
| cand MC | 0.992 | 0.469 | 0.4653 | 0.467 | 0.452 |
| cand MD (missdecay m .1 d .1) | 0.990 | 0.513 | 0.5073 +- 0.0055 | 0.516 | 0.452 |
| cand MDE (MD + m .2 in first 36 h) | 0.987 | 0.519 | 0.5120 +- 0.0055 | 0.521 | 0.452 |

(For scale: our four submitted round-2 files realised 0.424-0.429 on the same slates.)

- **MD vs shipped r3c defaults: +14.4 +- 0.6 pts** (z 24, halves +15.5 / +13.4). Split: warm rule +8.45 +- 0.51 (z 16.4,
  halves +8.9 / +8.0), cold rule (lift -> clicks) +5.95 +- 0.31 (z 19; the lift item is never on a cold slate).
- **MD vs cand L1 (plain most-recent click): +8.4 +- 0.5** (z 18.3, halves +8.7 / +8.1).
- **MDE vs MD: +0.47 +- 0.11** (z 4.3, halves +0.27 / +0.67); both-on h2h +18.2 +- 3.3 on 1,012 rows. Lever.

## Why this is not an on-slate artefact
The lower-bound number counts an off-slate pick as 0, so it favours whatever the field offered. Three checks that do not:
1. **Both picks on the same slate (user chooses between them):** MD's pick vs shipped pick 0.378 vs 0.320 = +5.8 +- 1.9
   (7,233 slates); MD vs L1 0.401 vs 0.240 = +16.1 +- 1.8 (6,921); MD vs MC 0.411 vs 0.194 = +21.7 +- 1.7 (6,639).
2. **Model-valued off-slate picks** (MNL choice model fitted on half the users' test slates, calibrated on the other half,
   an off-slate pick is worth e/(S+e) after adding itself): MD vs shipped warm rule +5.5 +- 0.5 (z 11.8). Model-dependent; treat as a middle estimate.
3. **Within-input cut** (history < 11 Jan or < 12 Jan -> remaining round-1 game slates; independent of the round-2 labels
   the MD constants may have been tuned on): MD vs shipped warm rule lower bound +13.3 +- 0.6 / +14.6 +- 0.6, both-on
   h2h +18.4 +- 2.7 / +16.8 +- 2.9. (There MC has the higher lower bound, +3.4, because the round-1 field offered count-like
   picks, but loses the both-on h2h to MD by -33 +- 6: lower bounds follow the field, h2h does not.)
- **Shuffled control** (each user gets another user's history): MD vs shipped -0.27 +- 0.11. ~0.
- Plateau, not a knife-edge: every miss-penalised count rule I tried (m .1-.35, game-only or all events, with/without decay)
  is +7.0..+8.7 over the shipped warm rule.

## Why round-3 labels cannot decide this
The gain sits entirely in users who have game clicks in the feedback (blind r2, MD vs shipped warm rule):

| user group | share of clicked slates | shipped | MD | diff |
|---|---|---|---|---|
| warm, some item with >= 3 game clicks | 0.493 | 0.443 | 0.594 | +15.2 +- 0.8 |
| warm, max 1-2 game clicks | 0.275 | 0.403 | 0.435 | +3.2 +- 0.8 |
| warm, logging clicks only | 0.095 | 0.363 | 0.366 | +0.3 +- 0.3 |
| cold | 0.137 | same | same | 0 |

Round-3 input had no game slates, so every round-3 user is in the "+0.3 +- 0.3" row: a round-3-label comparison of L1 vs MD
is expected to be a tie or noise, while round 4 (~80 % of users with round-3 game history) is in the top rows. A win of
5+ game clicks on one item -> that item wins 81 % of the user's next-round clicked slates (6,296 slates); no wear-out
across the 5 days of the round (MD warm share by day 0.489, 0.521, 0.516, 0.541, 0.535).

## Pre-written bar (in `a2.py` / `a4.py` headers before the confirming runs)
Bomb: >= +1.0 pt/row over the shipped rule on blind r2 labels in the lower-bound accounting, z >= 3, both user halves
positive, AND both-on h2h > 0 at z >= 2, AND model-valued diff > 0; shuffled control ~0. All met (z 16.4 / 2.9 / 11.8).

## Change (r4fast/solution.py)
`SETTINGS` (line ~23) or `config.json`: `"WARM_RULE": "missdecay", "warm_m": 0.1, "warm_d": 0.1, "warm_early_h": 36,
"warm_early_m": 0.2, "warm_early_d": 0.1, "COLD_RULE": "clicks", "BURNT_SKIP": 0, "REPEAT_RECLICKED": 0` (= cand MDE), and
`"NU_WINDOW_DAYS": 5` (cand MDW5, same score on r2: 0.5121) so the cold item is counted on the game window - in round 4
the logging is 2.0M slates vs 400k game events, so an all-feedback count could be dominated by logging; on r2 the
logging-only top item scores 0.098 +- 0.007 on cold slates vs 0.407 +- 0.015 for the game-window top (+30.9 +- 1.4).
Do not ship `COLD_RULE: lift`.

## Caveats
- MD constants were presumably chosen with round-2 labels in view; the within-input cut and the m plateau argue against overfit.
- Round 3's click regime differs (5.5 % logging click rate vs 25 % in round 1); the rule only needs the round-3 game clicks, which will exist.
- Not passing: global m .15 (+0.44 +- 0.18, z 2.4) / m .2 (+0.38 +- 0.26) over MD - same family as MDE, no extra gain over it;
  switching to the cold item when the MD score is low (-0.25 +- 0.06 .. -0.79 +- 0.11).

## Probes
`C:/Users/reddy/OneDrive/Desktop/Huawei/work/disc12/B/a8.py` (real solution.py configs on r2 labels; log `a8.log`),
`a9.py` (m/d sweep, `a9.log`), `a4.py blind|within|shuf` (rule emulation, h2h, model valuation, control; logs `a4_*.log`),
`a7.py` (user-group split, cold items), `a6.py` (wear-out).
