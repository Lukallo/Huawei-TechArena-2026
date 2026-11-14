# PREREG, item-appeal representation probe. Written 14 Nov BEFORE any run on the held-out test parts.

Screening so far used only the fit parts (inner split: first 80 % of fit -> last 20 % of fit): explore1-4.out.
What the screening showed (inner split, nothing from the held-out parts except the two lines labelled ORACLE in explore1):
- dead on inner: conditional-on-click share, Bradley-Terry without an outside option, taste-cluster / propensity-tercile
  segment appeal, click-vector neighbour pooling, log ctr + w * taste (all <= +0.005, mostly negative).
- "a click happens" IS item-driven (slate click rate 0.10 -> 0.22 across quintiles of the slate's summed CTR).
- the absolute spread of true item appeal is the same in every viewer event-index band (sd 0.037-0.049) while the base
  click rate falls 0.166 -> 0.05: the index effect is ADDITIVE (an item-independent click component that fades), not a
  multiplicative / logit shift (which is what the dead choice model assumed).

## Hypotheses, ranked by expected size before the confirming test
1. **H1 additive-excess appeal** (expected +0.005..+0.015 slate_acc). p(click | item i, viewer index k) = alpha_i + beta_k.
   Estimator: residual r = y - p_k (p_k = pooled per-impression click rate at index k in the fit period),
   score_i = sum(w_k r) / (sum(w_k) + pn), w_k = 1 / (p_k (1 - p_k)) normalised to mean 1 (inverse variance).
   Variants reported to attribute the gain: (a) subtraction only, w = 1; (b) subtraction + inverse-variance weights
   [the pre-registered variant]; (c) = (b) with a per-user additive offset in the baseline.
   NOTE: this touches event index, which #91/#105 own ("weighting by the user's event index"); the coordinator must
   dedupe. It is in this probe because it answers "what is the right numerator" (excess clicks over the audience baseline).
   Control: the same estimator with the event-index labels permuted across fit impressions (must be ~0 vs CTR, < 2 SE),
   and with item ids permuted in the fit period (must be ~chance).
2. **H2 selection-aware shrinkage** (expected: unclear; not visible to slate_acc). Serving offers the argmax over the
   catalogue, so what matters is the held-out outcome of the TOP items of an estimator, where the winner's curse makes
   the prior strength matter. Test: top-N items (N = 50, 100) by smoothed CTR with pn = 200 vs pn = 20 (fit period);
   metric = held-out win share of those items in clicked test slates (clicks / impressions in clicked slates), paired
   difference, user bootstrap. Its own bar (the slate_acc bar cannot apply): >= +0.03 win share at >= 2 SE on both splits
   for both N = lever; anything else FAIL. H1(b) top-N is reported alongside.
3. **H3 conditional-on-click share** (expected <= 0 after screening). clk / (imp in clicked slates + w0 * imp in
   no-click slates), w0 = 0.3, pn = 50 (best inner cell on both splits), and Bradley-Terry lam = 20.

## Test
- Splits: A = 80/20 by event time; B = fit 6-7 Jan UTC, test 8 Jan. Metric: slate_acc on held-out clicked slates, random
  tie-break seed 0, paired vs smoothed item CTR (prior 20, fit-period counts), 1,000-resample bootstrap over users.
- Hyper-parameters (pn for H1) are chosen on the inner split, then the estimator is refitted on the whole fit part.
  User history / index baselines come from the fit part only. Held-out labels are used only for scoring.
- Bars: BOMB >= +0.03 at >= 3 SE on both splits and control ~0. LEVER >= +0.005 at >= 2 SE on both splits. Else FAIL.

## Amendment (after run 1, before run 2)
Run 1 (kept in run1_bug/) had an implementation bug in H1(b)/(c)-weights: an event-index bin with a few fit impressions and no
click gave p_k = 0, weight = inf, NaN scores (slate_acc = chance on both inner splits and on test B). Fix: p_k shrunk to the
global rate with 50 pseudo-impressions, clipped to [0.01, 0.9]. Nothing else changed; hypotheses, variants, bars as above.
Run-1 numbers for H1(a), H2 (CTR rows), H3 are unaffected by the bug and stand.
