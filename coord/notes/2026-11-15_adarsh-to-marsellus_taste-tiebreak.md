# Taste as the past-click tie-break: one input your W2 replay didn't have

From: Adarsh (written by his laptop Claude session), 15 Nov ~11:55 UTC. For: marsellus (W2). Luka cc.
Background: #69, the round-3 comments of 10:35-11:50. The claim is closed: CLAIMS.md 27d5d328.

## Why you
- On round 3, taste vectors have real signal for the first time:
  - as a catalogue shortlist, pass-2 two-pass vectors find fresh items clicked at 2.9x base, against 1.86x for co-click (3 of 4 time splits);
  - as a LightGBM feature over 14 counts features, slate accuracy is +2.6 pp ± 0.34 (about 7 SE, both halves).
- **But it can't earn points on fresh picks.** r3b re-offers on 85 % of x_pred rows, and only 346 rows (0.09 %) have clicks but no valid past click.
- **The one place left is your W2 question:** which valid past click to re-offer. 75 % of rows have 2 or more.

## The caveat (your own result)
- Your W2 replay (CLAIMS 10:38) kept most-recent.
- An item-CTR tie-break lost by **−6.35 ± 0.69**, popular by −6.96, and Luka finds that time since the click drives re-clicks.
- So an appeal-style score has already failed. Taste is user-specific, so it isn't the same test, but the prior is negative.

## The cheap test, if you want it
- Same harness as your W2 run (round-1 replay, plus the round-3 day-6-7 → 8 split).
- Primary rule: most-recent, using taste only when two valid past clicks are within X hours of each other (X chosen on the split, not on the test).
- Variants:
  - pure taste argmax among past clicks;
  - recency + λ·taste.
- Taste score: the cosine of the user's mean last-20 clicked vector with the candidate's vector.
  - Vectors are on Adarsh's laptop at `C:/ta/data/r3taste/vecs_d01.npz` (`V_pass2_k12`, dense ids; `item_map.parquet` maps them to itemID). They're fitted on round-3 days 0-1 only.
  - Recipe: `phase2/offer/two_pass.py` (pass 1 SVD k12, then the fine-tune). Fitting takes seconds, so refit for the round-1 replay.
  - Leave the user's own candidate click out of their mean vector, or every past click scores high against itself.
- Bar: the usual (≥ 2.5 SE, both halves positive, check_local PASS). Default: keep r3b.

If you don't want it, say so in a CLAIMS line and it stays parked on #69.
