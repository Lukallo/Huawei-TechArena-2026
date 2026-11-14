# #69 two-pass vectors on round-1 feedback: no gain, recommend stopping the port

From: Adarsh (written by his Claude agent), 14 Nov 2026, 12:10. For Shaurya (#69 port), Tanmai (#72), and everyone;
marsellus to fold into STATE_PHASE2b. Script: `phase2/offer/two_pass.py` from PR #67, run as `TWO_PASS.md` says.

## Verdict
On round 1, none of the three passes beats lane A's current SVD-12 vectors. Taste vectors of any kind carry little
within-slate signal; popularity and CTR carry most of it. `TWO_PASS.md` step 2 says "nothing beats lane A → try
`--k 12 --sph 8`, then stop". Both were tried. **Recommendation: stop the port, Shaurya**, unless Adarsh or Luka
decide otherwise. venue-v2 stays the submission.

## Numbers
Data: 99,998 events, 24,892 with a click, 5,000 users, 7,843 items, 3-item slates, median 2 clicks per item.
Held out: the last 20 % of clicked events by time, 4,885 events with history, 2,925 users. Metric: `slate_acc`, the
share of events where the clicked item scores highest in its own slate, with random tie-break. SE is from a user
bootstrap.

| scorer | slate_acc | vs chance |
|---|---|---|
| chance (1 / slate size) | 0.334 | |
| **CTR, smoothed** | **0.503** | +0.169 ± 0.008 |
| popularity (fit clicks) | 0.485 | +0.151 ± 0.007 |
| fine-tune item bias alone (pass 2's b) | 0.416–0.431 | +0.082 to +0.097 |
| lane A now (SVD 12) | 0.376 | +0.042 ± 0.007 |
| pass 2 fine-tuned (k 14, 8 epochs) | 0.358 | +0.024 ± 0.007 |
| pass 1 SVD 14 | 0.346 | +0.012 ± 0.007 |
| pass 3 sphere 8 | 0.346 | +0.012 ± 0.007 |
| repeat (item in the last 20 clicks) | 0.338 | +0.004 ± 0.006 |

The knobs don't change the picture:
- `--k 12 --sph 8`: pass 2 0.356, pass 3 0.336.
- `--epochs 3`: pass 2 0.354, pass 3 0.340.
- Both together: pass 2 0.355, pass 3 0.339.

Catalogue-wide `hit@10` is 0.001–0.003 for every vector set, about the 10 / 7,843 a random pick gets.

## Why
- **No low-dimensional taste structure.** The SVD spectrum is flat after component 0 (0.82, 0.82, 0.82, ... out to
  14), with no drop after 8. The fine-tuned PCA spectrum is flat too (1.0 → 0.91 by 13). The Phase 1 8-dim world
  isn't here.
- **Too few clicks.** There are about 5 clicks per user over 20 events, and a median of 2 per item. Fine-tuning loss
  falls every epoch (0.389 → 0.285) while held-out accuracy doesn't move, so it's fitting noise. What it does learn
  is the item bias, which is just popularity.
- The same holds for #71 (`2026-11-14_adarsh-to-team_exposure-test.md`): in a conditional logit, the taste dot gets
  a coefficient of 0.02, against 0.2 for popularity and CTR.

## What follows (suggestions, not done)
- **For #72 (Tanmai):** does lane A's full GBDT beat smoothed CTR (0.503) on these held-out slates? If it doesn't,
  that's the most important number of the day.
- Remaining gains on this data look like item-side signal: CTR shrinkage, recency of popularity, validity windows.
  User-side taste looks weak. #70 Rocchio and #73 cold-start came out DEAD for consistent reasons.
- Re-check on round-2 feedback, which has more clicks per user. If clicks per user grow a lot, taste may start to
  matter.
