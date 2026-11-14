# Issue #100: capped appeal blend, pre-registration (written 14 Nov 2026 BEFORE any run in cap/)

Question: is alpha 1 + decayed CTR + item-share cap a positive-EV change for round 2 vs alpha 0 (shipped), and at
which cap? Builds on conc/ (one split, user-only bootstrap, +0.020 +- 0.017 at cap 10%).

## Splits (no leakage across the cut)
- S1: fit 6 Jan (t < 1736208000) -> test 7 Jan (1736208000 <= t < 1736294400)
- S2: fit 6-7 Jan (t < 1736294400) -> test 8 Jan (t >= 1736294400)
- S3: fit 6 Jan -> test 8 Jan (the conc/ split)
Per split, everything (prepare.py history/item ids, lane A seeds 0,1,2, CTR priors, decayed-CTR t_end, popularity list,
user histories) comes from the fit window only. Test day = every event of that day; history = the user's fit-window
clicks (last 50). Candidates as solution.py: model.candidates(h, 50) + 10 most-clicked fit-window items. No validity
filter on 7/8 Jan (catalogue windows start 9 Jan), same deviation as conc/.

## Settings (all splits)
alpha 0; alpha 1 dctr uncapped; alpha 1 dctr cap c for c in {5, 10, 15, 20, 30}%. At the chosen cap c*: alpha 1 plain
CTR + cap c* (check) and alpha 0.5 dctr + cap c*. (All caps are computed for these too, only c* is headline.)
Cap rule (issue #100 / solution.py spec): N = test rows, cap = floor(c N); rows in timestamp order; offer the best-ranked
candidate whose running count < cap; if all candidates are at the cap, offer the top one; count += 1.

## Metric
V = realised test-day CTR of the offered item, offer-weighted: mean over rows of clicks_test(i) / impressions_test(i)
(raw, one impression per displayed item per event); rows whose item has no test-day impression are dropped (coverage
reported). dV = V(setting) - V(alpha 0), paired. Pooled dV = mean of the three splits' dV.

## Uncertainty
- Two-way bootstrap (1,000 reps): independent Poisson(1) weights per user (keyed by user_id) and per item (keyed by
  item key), the SAME weights across splits and settings (so pooled SE carries the S1/S3 shared fit and S2/S3 shared
  test day). Row weight = w_user * w_item(offered item); the item's test CTR is recomputed from user-weighted
  impressions/clicks. SE = sd of bootstrap dV. P(dV > 0) = share of bootstrap reps with dV > 0 (centred at the point
  estimate, as drawn). Worst plausible = point - 2 SE.
- User-only bootstrap also reported (comparability with conc/).
- Item jackknife on S3 (6->8 Jan) at c* and at 10%: (a) evaluation-drop: remove the rows offered item i from both
  settings, recompute dV, for every offered item -> jackknife SE and the max single-item swing; (b) candidate-drop:
  delete the top-3 items by contribution to dV from the candidate pool and re-run the allocation; (c) contribution
  decomposition dV = sum_i (share_s(i) - share_0(i)) ctr_test(i), top items listed.

## Cap-picking rule (fixed now)
c* = the cap in {5,10,15,20,30}% with the best mean dV (point) over S1, S2, S3 for alpha 1 dctr; ties (within 0.001)
go to the larger cap. Note: c* is chosen on the same splits, so its pooled dV is optimistic by a selection margin;
this is stated, not corrected.

## Bar (issue #100)
- SHIP: dV(c*) > 0 on every split AND pooled dV >= 2 SE (two-way).
- INFORMED BET: dV(c*) > 0 on every split, pooled > 0 but < 2 SE (then subject to the round-1 label check,
  phase2/appeal/decide_r2.py).
- DEAD: any split <= 0, or pooled <= 0.
- Fragility flag (reported, not a gate): if dropping one item (jackknife a) turns pooled S3 dV <= 0.
- Patch for solution.py is written only if every split is positive.
