# Lane A within-slate AUC on pooled slates: pre-registered rule (written 2026-11-14 17:45 UTC, before any variant runs)

Goal (Mithil): raise lane A's WITHIN-SLATE AUC on pooled slates. Base: shipped OfferModel defaults, 0.7742 on the
round-2 input, 80/20 split, serving-like histories (`phase2/probes/2026-11-14_round2_gbdt/pooled.py`).

## Data
Round-2 input from `luka/round1-labels` (`venue_data/round-2/phase-2-round-2-input/`; feedback.jsonl gzipped in git).
Local unzipped copy for the executors: `/tmp/claude-0/-home-user-Huawei-TechArena-2026/d287c916-ab6b-5ae8-aaa1-536e9363e1f6/scratchpad/r2/venue_data/round-2/phase-2-round-2-input/`.
175k events: 6-8 Jan organiser slates + 9-13 Jan round-1 pooled slates.

## Splits (both decide)
- **A (80/20):** cut = timestamp of event int(0.8 n) by time (~12 Jan 04:00 UTC); test = every later event (12-13 Jan).
- **B (11 Jan):** fit < 2025-01-11 00:00 UTC (1736553600); test = events in [1736553600, 1736640000) (11 Jan, pooled).
  (Not "13 Jan only": its permuted control was 0.550 in pooled_replicates.out, cause unknown.)
Fit on events strictly before the cut (`OfferModel.fit(train_rows, t_end=cut)`). Test histories = training period
only (`offer.logs_from_rows(train_rows, None)`). Test slates = one-click slates with >= 2 items. Same slates for
every scorer within a split.

## Variants
- **Executor A:** a copy (subclass) of OfferModel with extra item features computed like lane A's other item counts
  (as-of the row's time for training rows, end-of-window at serving): A1 `item_dctr` (time-decayed CTR, tau 48 h,
  prior 20 toward the decayed global rate); A2 `item_addx` (additive event-index excess: sum over the item's
  impressions of (click - p_k) / (impressions + 20), p_k = pooled click rate at the viewer's event index k, shrunk
  with 50 pseudo-impressions); A3 both. Decision variant: **A3** (A1, A2 reported).
- **Executor B:** a copy of OfferModel whose GBDT TRAINING rows get item click / impression / CTR features from the
  WHOLE fit window counted over the other users only (K = 5 user folds, counts scaled by K/(K-1)), as at serving;
  serving unchanged. Decision variant: **B1**.

## Rule (per decision variant; everything paired against the shipped OfferModel on the same slates)
**PASS iff ALL of:**
1. within-slate AUC difference vs shipped has z >= 2 (1,000-resample user bootstrap) on split A AND on split B, at
   seed 0;
2. the same difference is > 0 on both splits at seed 1;
3. permuted-item-id control (every training-period item id mapped through one random bijection, seed 0; test ids
   untouched) for the decision variant: within-slate AUC < 0.52 on both splits.
Also reported (not deciding): slate_acc (same bootstrap), and the difference vs plain smoothed CTR (prior 20) and vs
mode 2 (user's past-click count of the item in the training period + 1e-3 CTR tie-break).
No tuning on test slates. Anything that PASSES still needs check_local and an independent review before it can go
into a submission.
