# #95 L1 stage 1: within-slate choice model on round-1 slates (Nihal / nihal, written 14 Nov 2026 13:03 UTC, before any result)

Why: #95 L1 proposes fitting the pick itself (which item of the slate the user chose) instead of lane A's per-impression
p(click). Stage 1 asks whether a choice model on cheap as-of features beats the best single scorer we have on the
round-1 slates, before pooled round-1 events (the issue's real target) exist. Prototype only, in phase2/choice/; no
venue changes.

## Data and splits (round-1 feedback.jsonl; days in UTC)
- Stats windows: features for an event use only impressions/clicks in its stats window, never the event's own day.
- **Train**: 7 Jan clicked slates, stats from 6 Jan. Early stopping on the last 25 % of 7 Jan events by time.
- **Test**: 8 Jan clicked slates, stats from 6-7 Jan (t_end = 8 Jan 00:00).
- Clicked slates only (the model ranks items within a slate; a no-click slate has no pick).

## Features per (event, item, user), all from the stats window
item: smoothed CTR (n 20), decayed CTR (tau 48 h, n 20, as #89), log1p impressions, log1p clicks, hours since first
seen (NaN if unseen); user: log1p clicks, log1p impressions (user rank, #91's signal); user x item: times shown to
this user before, clicked by this user before. No slate position, no lane A score (lane A is fit on the same days, so
its score would leak in-sample), no item id.

## Model
LightGBM `lambdarank`, groups = events, label = clicked, num_leaves 31, learning_rate 0.05, min_data_in_leaf 50,
feature_fraction 0.9, max 2,000 rounds with early stopping (100) on the held-out last quarter of 7 Jan, metric
ndcg@1. Seed bag 0, 1, 2 (mean score).

## Decision (one comparison)
Within-slate AUC on 8 Jan clicked slates, all users, paired user bootstrap 1,000 reps (as phase2/appeal, phase2/dctr).
- Baseline = decayed CTR alone with the same 6-7 Jan stats (0.680 in phase2/dctr's run).
- **PASS iff CHOICE - baseline >= +0.005 and >= 2 SE, AND the control (same model trained on labels shuffled within
  each 7 Jan slate) does not beat the baseline by more than 2 SE.**
- Reported only: plain CTR alone, CHOICE without the user features, CHOICE without the user x item features, feature
  importance (gain), AUC split by user click count (0, 1-5, 6+).

## What happens with the result
- PASS: stage 2 = retrain on pooled round-1 events once the labels land (#85 tools give the slate shape first), and
  the same gate on held-out pooled events. Wiring into solution.py is a later, separate decision with review.
- FAIL: note it on #95; the features or the setup don't beat decayed CTR on round 1, so stage 2 needs a reason.

## Result (13:07 UTC, RESULT_r1.txt, run after the pre-registration commit a6c353e1): FAIL (DEAD for stage 1)
Train 6,879 clicked 7 Jan slates (20,593 rows); test 4,983 clicked 8 Jan slates, 2,997 users.
- **CHOICE - decayed CTR alone = -0.0143 +- 0.0038 (z -3.8)**: below the baseline, not above it. FAIL.
- Control (shuffled labels) AUC 0.537, -0.143 vs baseline: behaves as it should, so the gap isn't a harness bug.
- Reported only: decayed CTR alone 0.6802 vs plain CTR 0.6698 (+0.0104 +- 0.0026, same as phase2/dctr). Without user
  features CHOICE is -0.0292 vs baseline; with them +0.0149 +- 0.0037 over that (user rank matters, as #91 says).
  The user x item features got zero gain. Feature gain: dctr 805, hours since first seen 192, ctr 157, user
  impressions 104. Every user-history group is below the baseline (0 clicks 0.666 vs 0.690, 1-5 0.664 vs 0.679,
  6+ 0.672 vs 0.681).

Caveat, not a rescue: early stopping on ndcg@1 stopped at iteration 2 (seed 0), so with one day of 3-item slates the
ranker barely trained and mostly re-expresses dctr. That's a limit of this setup on round-1 data. Stage 2 on pooled
round-1 events (bigger slates, every team's offer) would need its own reason and its own pre-registration: e.g. more
training days, a pairwise-AUC early-stop metric, and dctr as a fixed offset rather than a feature to relearn.
No tuning was done after seeing this result.
