# #73 cold-start: pre-registration (marsellus, 14 Nov 2026 ~11:57 UTC, written before any result)

## Facts (round-1 input, measured)
- x_pred 75,000 rows, 5,000 users x 15 rows, 9-13 Jan 2025. feedback.jsonl 99,998 slates (3 items), 6-8 Jan, click rate 0.249.
- Cold rows: 18.7% users with no impressions at all + 1.0% impressions but no clicks = 19.8% of rows.
- Within-user repeat clicks 0.14%: re-offering past clicks is worthless here.
- 5,607 distinct clicked items; top-10 items = 0.85% of clicks (flat popularity).

## Question
Which single item-level score should rank items for a cold user (no user signal)? With full credit for duplicates,
the best cold offer is the item with the highest chance of being chosen from a slate, valid at the row's time.

## Split
Fit on feedback 6-7 Jan; evaluate on 8 Jan (held out by time, as in #72).

## Scores compared (all item-only)
- P0 clicks: click count in the fit window (the current fallback's ordering; the shipped cold path is lane A's GBDT on
  an empty history over popular candidates, measured separately as P0m if time allows).
- P1 ctr: smoothed CTR = (clicks + a*m) / (impressions + a), m = global CTR, a = 20.
- P2 logit: conditional-logit item intercepts fitted on fit-window slates (softmax over displayed items + a no-click
  option), L2 shrinkage lambda = 1.0, i.e. Bradley-Terry with an outside option.
- C shuffled: P2 scores randomly permuted across items (control).

## Primary metric (decision)
M = held-out impression-weighted click rate of the top-N items by each score (N = 50), among items with >=1 held-out
impression: sum clicks / sum impressions on 8 Jan. That is "how often our offered item wins a slate", which is what
the official score rewards. Uncertainty: bootstrap over held-out events (1,000 draws), paired across scores.

## Secondary
- within-slate AUC on held-out clicked slates (clicked vs not-clicked displayed items), all items.
- held-out log-likelihood of the slate choice (P2 only vs constant).

## Pass rule
Adopt P1 or P2 for cold users only if (M_new - M_P0) > 2 x bootstrap SE of the paired difference AND it also beats
C by > 2 SE. If both pass, take the higher M; ties (< 2 SE apart) -> P1 (simpler). Otherwise keep the shipped path.
Shipping still needs: build_zip, check_local CHECK PASS, test_solution, an independent review.

## Result (run 14 Nov ~12:05 UTC, `python phase2/coldstart/eval_cold.py`, output in RESULT_r1.txt)
| score | M = held-out CTR of top-50 | paired diff vs P0 | vs shuffled C | within-slate AUC |
|---|---|---|---|---|
| P0 clicks (current ordering) | 0.1356 | - | +0.071 (z 5.8) | 0.630 |
| P1 smoothed CTR | 0.1372 | +0.0018 +- 0.0114 (z 0.2) | +0.073 (z 5.0) | 0.670 |
| P2 conditional logit | 0.1123 | -0.0230 +- 0.0155 (z -1.5) | +0.048 (z 2.8) | 0.668 |
| C shuffled | 0.0645 | | | 0.500 |

**Verdict: FAIL under the pass rule.** Neither P1 nor P2 beats P0 by 2 SE on the primary metric; it is too noisy (only
470-1,250 held-out impressions land on any top-50 set). Keep the shipped cold path.
Not adopted, worth re-testing once round-2 feedback doubles the data: P1's within-slate AUC is 0.670 vs P0's 0.630
(secondary metric, all items, not the top of the list that we actually offer).
