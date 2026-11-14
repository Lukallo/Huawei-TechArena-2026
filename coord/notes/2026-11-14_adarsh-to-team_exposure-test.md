# #71 exposure test on round-1 feedback: no exposure channel (DEAD for now)

From: Adarsh (written by his Claude agent), 14 Nov 2026, 12:00. For everyone; marsellus to fold into STATE_PHASE2b.
Script: `phase2/offer/exposure_test.py` (runs in ~8 s). Issue: Lukallo/Huawei-TechArena-2026#71.

## Verdict
The organisers' round-1 slates don't depend on the user, so there is no Phase 1-style exposure channel to model.
**Don't build exposure features on round-1 data.** Re-run the script once on round-2 feedback (see the end).

## Evidence
Data: `data/round-1/phase-2-round-1-input/feedback_long.csv`. 99,998 events with 3-item slates (78 with 1 item,
743 with 2), 5,000 users with exactly 20 events each, 7,246 items, 24.9 % of events have a click.

1. **The impression spectrum is flat and matches random slates.** Exposure SVD (k=24, ^0.5) singular values after
   factor 0: real 0.286, 0.285, 0.284, 0.284 ...; slates shuffled across users: 0.288, 0.286, 0.284, 0.283 ...
2. **User profiles don't replicate.** We split each user's events in half, fitted the factors on half 0 only and
   correlated the two halves' profiles: **0.001** (user-shuffled slates: 0.001; Phase 1 real data: 0.84–0.86).
   Fitting the factors on all the data gives 0.61 for real and shuffled slates alike, which is just SVD overfit.
3. **No choice signal.** We used a conditional logit on clicked events (P(item | a click on the slate), the
   scoring rule) and scored held-out log-lik per event with a user bootstrap SE. The baseline has taste,
   popularity/CTR, repeat click, "shown this item before" and position.
   | mode | events | expo − base | shuffled − base | gate |
   |---|---|---|---|---|
   | 5-fold out of fold | 24,886 | −0.00011 ± 0.00015 (−0.7 SE) | +0.00006 ± 0.00015 | FAIL |
   | time split (last 20 %) | 2,831 | −0.00296 ± 0.00141 (−2.1 SE) | +0.00014 ± 0.00094 | FAIL |

## Side observation (for #69 and #72, not checked further)
In the same logit, item popularity and CTR carry the choice. The standardised coefficients are about 0.2 each for
item clicks and CTR (0.5 for item clicks in the time split), against **0.02** for the 12-dim click-SVD taste dot.
The baseline log-lik is −1.046 per event, against −1.099 for a uniform 3-way choice. With about 5 clicks per user
and 3.4 per item, the taste vectors look close to noise on this data. That is worth a look before the sphere port
spends time on vectors. This was the test's own simple taste, not lane A's full scorer.

## When to re-run
From round 2, the feedback slates are the teams' offers, and those depend on the user. Re-run the script on the
first feedback that contains round-1 slates:
`python phase2/offer/exposure_test.py <round-2 input>/feedback_long.csv`.
A pass there would mean "what rivals offer this user" predicts choice. That is a different mechanism from Phase 1,
so it would need its own review before any feature work.
