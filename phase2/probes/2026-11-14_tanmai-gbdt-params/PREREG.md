# Pre-registration: lane A LightGBM settings on top of #120 (Tanmai, 14 Nov)

Written and committed before any variant was run.

## Question
Does any change to lane A's LightGBM settings raise held-out within-slate AUC on round 1, on top of the #120 fix?

## Baseline
Lane A as `venue_offer.fit_model` builds it, with `offer.py` from `luka/short-fixed-rounds` (PR #120, copied read-only
into this folder) and `short_fixed_rounds=100`. The tree count of the submitted `model_r1sf.zip` isn't recorded on
main; 100 is the value that reproduced #120's gain in discovery run 6. Effective GBDT settings (offer.py defaults
merged over toolkit/gbdt.PARAMS): num_leaves 31, min_data_in_leaf 200, learning_rate 0.05, feature_fraction 0.8,
bagging 0.8 / freq 1, lambda_l2 10, 1 seed.

## Variants (one change each, everything else as baseline)
| id | change |
|---|---|
| V1 | num_leaves 15 |
| V2 | num_leaves 63 |
| V3 | min_data_in_leaf 800 |
| V4 | lambda_l2 30 |
| V5 | learning_rate 0.025 with 200 trees (same total step) |
| V6 | 3-seed bag (n_seeds 3) |

## Splits and metric
- Split A: last 20 % of clicked events by time held out (`two_pass.py` split; 4,885 slates with history).
- Split B: fit on 6–7 Jan, test on 8 Jan clicked slates with history.
- Primary metric: within-slate AUC (clicked item vs the other shown items, ties 0.5, mean over held-out clicked
  slates). Secondary: slate_acc (random tie-break). Paired difference variant − baseline, user bootstrap (300).
- Lane A is fitted only on events before the cut.

## Pass bar (per variant)
PASS only if all hold:
1. AUC difference ≥ 2 SE on split A **and** on split B, at seed 0.
2. AUC difference > 0 on both splits at seed 1 (baseline also refit at seed 1).
3. slate_acc difference not below −1 SE on either split at seed 0.
Six variants are tested, so one false pass at seed 0 is plausible by chance; condition 2 is the guard. A PASS is
reported as a [lever] issue (default-off setting, independent review needed). Anything else is reported, not shipped.

## Amendment before any run (same session, no results seen)
Split B changed to **fit on 6 Jan, test on 7 Jan clicked slates with history**. The 8 Jan cut (1736294400) is only
113 s from split A's cut (1736294513), so "A and B" would be nearly the same test. 6→7 Jan is a genuinely different
period (Adarsh's run 2 used it). Everything else unchanged.

## Not in scope
Training-split fractions and refit_all (Adarsh's 14:59 sweep), CTR features (#89/#91), objectives (lambdarank DEAD),
CatBoost (#68).
