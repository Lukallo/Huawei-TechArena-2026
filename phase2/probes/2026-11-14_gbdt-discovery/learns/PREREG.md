# PREREG: "what the booster learns from" (discovery run 3, agent `learns`), written before any variant was run

Written 14 Nov after reading COMMON.md, offer.py, gbdt.py, catboost_run.py and reproducing the shipped scorer
(`shipped_repro.out`: within-slate AUC 0.6702, top-1 0.5118 on 2,831 one-click test slates). No variant run yet.

## Hypotheses, ranked by expected size (max 3)
- **H1 maturity mismatch of the item-count features (train as-of, serve end-of-window).** Training rows get
  `item_ctr / item_clk_share / item_imp_share` from as-of counts (an item has 4..40 impressions when its row is made);
  at serving `self.st` holds the whole window (about 41 impressions per item, more each round). The shares hide the
  absolute count, so the booster learns the average reliability of an immature CTR and under-trusts the mature one.
  Change: training rows get these three features from the WHOLE fit window, counted over the other users only
  (K=5 user folds, counts scaled by K/(K-1)), never from the row's own user. Everything else as shipped.
- **H2 the score is conditional on a click.** 75 % of slates have no click; all their rows are label 0 and pull the
  model towards "will this user click at all" (user-level features). Change: GBDT training and early-stop rows =
  shown items of slates WITH a click only (as-of counts still use all impressions).
- **H3 the early-stop rows are never trained on.** The last 25 % of the span (most recent, most mature counts) is
  used only for early stopping, and the first 10 % is dropped. Change: after early stopping, refit on ALL GBDT rows
  (train + early-stop) for round(best_iter * n_all / n_train) trees.

## Test
- Splits: (A) the brief's 80/20 by event time (same as catboost_run.py); (B) fit 6-7 Jan UTC, test 8 Jan.
  Fit strictly before the cut; test labels never used; test histories as catboost_run.py builds them.
- Metric: `slate_acc` on held-out one-click slates (argmax = clicked, random tie-break, fixed seed) and within-slate
  AUC. SE = bootstrap over users (1,000 resamples) of the paired per-slate difference.
- Baselines on the same slates: smoothed item CTR (prior 20, the shipped feature formula) and the shipped scorer
  (OfferModel defaults, lgb, seed 0).
- Controls: (i) leak: training clicks scrambled within slates, histories rebuilt (catboost_run.sanity recipe), the
  variant must score ~chance (slate AUC < 0.52); (ii) noise floor: shipped seed 1 minus shipped seed 0, must be ~0.
- **BOMB**: variant - smoothed CTR >= +0.03 slate_acc at >= 3 SE on BOTH splits, variant - shipped > 0 at >= 2 SE on
  both, controls clean.
- **LEVER**: variant - shipped >= +0.005 (slate_acc or within-slate AUC) at >= 2 SE on both splits, controls clean.
- Otherwise FAIL. Each variant is run once per split at seed 0; seed 1 is a robustness repeat, not a second chance.
  Combinations of H1-H3 are exploratory and labelled so.
