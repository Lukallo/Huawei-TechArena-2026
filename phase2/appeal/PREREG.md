# Lane A vs item appeal on held-out round-1 slates (marsellus, 14 Nov 2026 12:10 UTC, before any result)
> Clock note: the UTC times written in this file were estimates that ran 10-30 min ahead of the real clock. The git commit times are authoritative; each section was committed before the result it describes was run.

Why: #73/#70 found item-only smoothed CTR ranks held-out slates at within-slate AUC 0.670 vs click-only user taste
0.551. Lane A has item_ctr features but trains in the "short" regime on 3 days (user-fold state). Is lane A better than
item appeal alone, and does adding appeal to lane A help?

- Fit: round-1 feedback 6-7 Jan through the real path (prepare.py -> venue_offer.fit_model, lane A defaults),
  seeds 0,1,2 (seed bag = mean of logits). Held out: 8 Jan clicked slates; histories = clicks before 8 Jan, as served.
- Scores per displayed item: A = lane A p(click) (seed-bag), R = smoothed CTR (clicks + 20 m)/(imps + 20) from the
  fit window, BLEND = logit(A) + alpha * logit(R), **alpha = 1.0 decides**; alpha 0.5 / 2 reported only.
  Control: BLEND with R permuted across items.
- Metric: within-slate AUC on held-out clicked slates, all users; paired user bootstrap (1,000).
- Decision: ship BLEND (alpha 1) for round 2 iff BLEND - A > 2 SE and BLEND - control > 2 SE. If R alone beats A by
  > 2 SE, flag it (bigger change, not for round 2 without review).
  Shipping still needs: implementation behind a switch, test_solution, build_zip + check_local CHECK PASS, review.

## Gate result (12:20 UTC, RESULT_r1.txt): PASS
B1.0 - A = +0.0154 +- 0.0027 (z 5.7); B1.0 - control = +0.0779 +- 0.0061 (z 12.8). R alone - A = +0.0167 +- 0.0034 (flag).
Built (alpha 1): test_solution 28/28, check_local CHECK PASS 75000/75000, wall 32.9 s.

## Safety check, added 12:25 UTC before running it (the gate above did not test it)
Seen after the gate: with alpha 1 the full-round offers collapse to 28 distinct items (top 5 = 97.5% of rows; alpha 0:
212 items, top 5 = 75%). The within-slate AUC gate does not test whether the few top items hold up (winner's curse).
Check: model trained on 6-7 Jan only (truncated input), predict x_pred with alpha 0 and alpha 1; metric = offer-weighted
held-out CTR of the offered items on 8 Jan impressions (sum over offered items of offers x clicks / offers x imps),
bootstrap over 8 Jan events. **Ship only if (alpha1 - alpha0) is not below 0 by more than 2 SE**, and report coverage
(share of offers whose item had 8 Jan impressions).

## Safety check result (12:30 UTC): non-inferior, so PASS by the rule; evidence thin
Model on 6-7 Jan, offers on x_pred: alpha 0 = 89 distinct items (top item 30% of rows), alpha 1 = **4 items (top item
77%)**. Offer-weighted held-out 8 Jan CTR: alpha 0 0.1676, alpha 1 0.2285, diff +0.057 +- 0.083 (z 0.7). The whole
estimate rests on ~6 items with 10-26 held-out impressions each; one alpha-1 item (21% of offers) had 0/15 on 8 Jan.
Recommendation: decide alpha with round-1 labels (after 15:30): the real pooled slates show how the alpha-1 items fared
when any team offered them. Prepare both zips for round 2.
