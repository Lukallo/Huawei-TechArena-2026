# PREREG, "sees" probe (what the GBDT scorer sees), written 14 Nov before any confirming test was run

Exploration done before this file (explore1-3.out, training-side descriptives only): no position effect on clicks;
display order == catalogue order; catalogue order predicts impression frequency but not CTR; item CTR is noise
limited (median 31 training impressions, ~3 clicks per item; item-effect over-dispersion z-variance 2.38); repeats
of (user, item) are 0.56 % of impressions.

## Hypotheses, ranked by expected size BEFORE testing
1. **H1 adjusted item appeal** (expected +0.01..+0.03). The booster's item signal is raw clicks/impressions. An
   impression is worth very different amounts depending on who saw it and when (click propensity by user event index
   0.55 -> 0.12, user-level propensity) and on the two rivals shown next to it. Feature: item appeal a_i from a
   slate choice model with an outside option, P(i | slate, u, k) = exp(a_i + b_u + c_k) / (1 + sum_j exp(a_j + b_u + c_k)),
   L2 on a and b. Serving stand-in: a_i is a per-item number, needs no slate. Variants A (a only), B (a + c_k),
   C (a + b_u + c_k). The pre-registered variant is C; A and B are reported to attribute the gain.
2. **H2 non-beta prior** (expected +0.005). Rank by the posterior mean of the item's click rate under a
   non-parametric prior (NPMLE on a grid, fitted on training counts) instead of linear shrinkage (clk + n*g)/(imp + n).
3. **H3 seen-and-skipped** (expected ~+0.002 on round 1 because repeats are rare; larger per affected row). Penalise
   an item this user was already shown and did not click. Reported on all test clicked slates and on the affected ones.

## Test
- Splits: (S1) the brief's 80/20 by event time (2,831 one-click test slates); (S2) fit 6-7 Jan, test 8 Jan.
- Metric: slate_acc on held-out clicked slates (random tie-break, fixed seed), paired difference vs smoothed item
  CTR, SE by bootstrap over users (500 resamples). Baseline CTR = (clk + n*g)/(imp + n), n = 20 (offer.py prior_n);
  n chosen on the inner split is also reported so the baseline is not a straw man.
- All hyper-parameters (L2 strengths, blend weights, penalty size) are chosen on an INNER split of the training part
  (first 80 % of train -> last 20 % of train), then refitted on the whole training part. Test labels are never used.
- Controls. H1: the same model with the (user, event-index) columns permuted across training events
  (must fall back to variant A: C_shuffled - A ~ 0). H2: prior fitted on counts with clicks permuted across
  impressions. H3: the seen-and-skipped flag permuted across test rows.
- Versus the shipped scorer: paired slate_acc and within-slate AUC of [shipped LightGBM margin + w * feature]
  minus [shipped LightGBM] on the same test slates, w fitted on the inner split (a late-fusion stand-in for adding the
  column; if it passes, the executor adds it as a real as-of column).

## Bars (from the run brief)
- BOMB: >= +0.03 slate_acc over smoothed CTR, >= 3 SE, on S1 and S2, control ~0 (|control| < 2 SE), and > 0 vs shipped.
- LEVER: >= +0.005 at >= 2 SE, control ~0.
- Anything else: FAIL.
