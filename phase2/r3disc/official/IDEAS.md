# Why official != realised: reverse-engineering the score (official agent, 14 Nov ~23:15 Dublin)

Folder: C:/Users/luka/AppData/Local/Temp/claude/aa3ac8f2a158dced/87e5f0f1-1cd6-4ef3-a3bb-0348b1bbf8d5/scratchpad/r3disc/official/

## Verdict
**Best-fitting formula: official = 100 x mean over ALL 75,000 rows (clicked or not) of the simulator's
P(our item chosen | slate, user clicks).** It is an expected value per row with equal row weight, not the share of
sampled clicks. Realised share is the same quantity weighted by each row's click probability.

It is NOT reproduced to 0.1: the simulator's true probabilities are not released, so the per-row probability has to
be estimated from the labels. Estimates land within 0.3 to 0.8 of both targets and move towards them as the model
sharpens; every formula that can be computed exactly from the labels misses at least one round by >= 2.3 points.
A hybrid (sampled click on clicked rows, expected value on no-click rows) gives the same numbers and cannot be told
apart; the policy consequences are identical.

## Evidence
| estimator of mean-over-all-rows E[P(ours wins given click)] | round 1 (target 27.17) | round 2 (target 48.53) |
|---|---|---|
| realised wins / clicked slates (exact) | 24.90 | 42.40 |
| all rows, win rate stratified by slate size only | 27.02 | 47.05 |
| all rows, GBM on our item, past-only features, user cross-fit | 25.44 (SE 0.27) | 47.97 (0.44) |
| all rows, same GBM + the user's later events (leave-this-event-out) | 26.37 (0.38) | 48.81 (0.45) |
| all rows, item-level GBM normalised per slate (same features) | 28.23 | 48.99 |
| calibration of the last two on clicked rows (model vs realised) | 24.49 / 25.90 vs 24.90 | 42.35 / 42.38 vs 42.40 |
| last two after removing their clicked-row calibration error | about 26.8 / 27.2 | about 48.9 / 49.0 |
| linear MNL with no-click option, all rows (miscalibrated on clicked rows by 1.3 / 3.1) | 26.91 | 45.55 |

SEs are user bootstrap (300) of the estimate given the fitted model; model error is on top (see the spread).

**The assumption-free part (round 2):** 14,651 rows (19.5 %) had a one-item slate (whole field offered the same
item). Every team scores 1.0 on them. They are only 13.8 % of clicked slates (4,668; click rate 31.9 %, the lowest of
any slate size). Counting them per row instead of per click adds +5.8 of the +6.13 gap with no model at all.
Round 1 had no one-item slate, and its gap is small (+2.27).

Why a past-only model undershoots in round 1: no-click rows are selected for rivals' items being weaker than the
features say, so our true share there is higher than predicted. Adding the user's later behaviour removes part of
that (25.4 -> 26.4).

### Rejected (exact from labels; R1 / R2; targets 27.17 / 48.53) - full table in candidates.csv
per-user mean over clickers 24.83 / 47.67; zero-click users as 0: 23.67 / 46.25; per (user, day) 25.03 / 45.26;
per-day 24.78 / 42.61; excluding new users 22.50 / 45.72; per-our-item mean 27.12 / 52.13; click-weighted by 1/n
28.38 / 58.79, by n 22.21 / 32.19; first click per user 30.27 / 43.87; excluding one-item slates 24.90 / 33.21;
wins / all rows 10.49 / 19.18; no-click = 1/n credit over all rows 24.49 / 46.04.
Tie handling cannot explain it: merged duplicates already give full credit in the realised number.

### Leaderboard plausibility (round 2, official scale, all rows, item-level model)
A team always on the slate: random slate item 45.2, worst item 28.7, best item with hindsight 71.6. Field
41.84 to 52.16 brackets the random-item level, which is plausible for a field that mostly offers the same kind of
item. On the realised scale the random-item level is 40.5 and the whole field would sit above it. This check is
weak (it cannot be run without the other teams' offers) and does not discriminate on its own.

## What the official metric rewards differently
1. **Every row counts the same, whatever its click probability.** Round-2 weights, rows vs clicks:
   | users by clicks in the round (of 15 rows) | row share | click share | our realised | our E all rows |
   |---|---|---|---|---|
   | <= 3 | 25.1 % | 7.0 % | 58.0 | 59.8 |
   | 4-6 | 25.1 % | 18.4 % | 52.9 | 55.3 |
   | 7-9 | 21.7 % | 25.3 % | 44.4 | 46.2 |
   | >= 10 | 28.0 % | 49.2 % | 35.2 | 35.8 |
   Clicked-row evidence gives heavy clickers 49 % of the weight; the official score gives them 28 %. Light users
   (<= 3 clicks) weigh 3.6x more than any clicked-row benchmark says. Round 1 shows the same shift (26.6 % of rows,
   7.4 % of clicks).
2. **Consensus rows are worth 1.4x more than they look** (19.5 % of rows vs 13.8 % of clicks in round 2). Leaving
   the field's common item on such a row costs the full difference on every row, clicked or not.
3. **Segments (round 2):** has valid past click 82.1 % of rows / 86.3 % of clicks (44.9 official points vs 40.0
   realised); new users 13.4 % / 11.5 % (3.0 vs 1.9); known without valid past click 4.5 % / 2.3 % (1.1 vs 0.5).
   New-user and no-history rules weigh about 1.2x and 2x more than on clicked rows.
4. **No luck, no variance, no click-raising value.** The score is linear in the per-row probability, so the per-row
   rule is unchanged: offer the item with the highest P(chosen | click) given the expected slate. Making the user
   more likely to click earns nothing. No reason to hedge or diversify.

## Round-3 consequences, ranked
1. **Plain mode 2 instead of the round-2 switching rule: still better on the official scale.** Round 2, exact
   on-slate (mode-2 pick on the slate on 100 % of rows; 2,924 rows differ, 1,766 clicked):
   realised +0.62 (SE 0.18), official scale +0.50 (SE 0.09). Holds on both user halves (+0.48 / +0.53) and on
   days 1-2 / 3-5 (+0.43 / +0.55). The switched rows: our pick's mean probability 0.269 vs mode 2's 0.397.
   Round 1 (mode-2 pick on slate 91.5 % of rows): +12.9 realised, +11.8 official scale.
2. **Change the yardstick for every rule test: mean over all rows, not over clicked rows.** Cheap version: compute the
   rule's clicked-row win rate per stratum (slate size x user segment) and weight strata by ROW share; better:
   model P on all rows (item.py). Example of a verdict that changes: the round-2 candidate `r2m4` vs submitted is
   +0.53 (SE 0.41) on the realised scale but +0.04 (SE 0.24) on the official scale; its gains sit on high-click rows.
   `r2alt` +0.14 (0.09) -> +0.13 (0.06); `r2riv` -0.01 (0.11) -> 0.00 (0.08).
3. **Never leave a likely consensus item for a speculative one.** Thresholds for switching away from the favourite
   that were tuned on clicked rows are too loose by the row/click ratio of consensus rows (about 1.4).
4. **Give new-user and thin-history rules their row weight** (13.4 % + 4.5 % of rows in round 2). Hindsight
   headroom on the slate is largest there: new users 22.5 now vs 70.1 best item on the slate (6.4 official points
   of headroom, upper bound that uses later behaviour, not achievable in full).

## Limits
- Reproduction is to about 0.3-0.8, not 0.1. The claim rests on: direction and size in both rounds, convergence as
  the model sharpens, the model-free +5.8 from one-item slates in round 2, and rejection of all exact alternatives.
- Official-scale numbers on no-click rows are MODELLED (item-level GBM, 5-fold by user, trained on clicked slates,
  features include the user's later events). Its clicked-row check for mode 2 minus ours: +0.62 modelled vs +0.62
  realised (round 2), +12.99 vs +12.90 (round 1). Round-1 level is 1.0 too high on clicked rows.
- No round-3 emulation (history to day T, test after T) was run here; all numbers are whole-round, with user-half
  and day-split confirmation only for item 1.
- Hindsight "best item" figures use later behaviour and are upper bounds.

## Scripts (all in this folder)
load.py, p1.py, p2.py (exact variants) | brute.py -> candidates.csv (exact candidate formulas) | feat.py (history
features) | model.py (past-only GBM) | mnl.py (linear MNL with/without no-click option, IPW) | loo.py (GBM with
later events) | item.py (item-level model, segment tables, mode 2 on both scales) | rng.py (leaderboard range,
user-activity strata) | alt.py (r2alt / r2m4 / r2riv on both scales, headroom by history size).
