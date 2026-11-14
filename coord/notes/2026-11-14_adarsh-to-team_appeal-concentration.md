# Appeal blend: does alpha 1 hold up 2 days out? (draft note to the team, 14 Nov 2026)

**Short answer: not as an argmax. Recommendation for round 2: no change (alpha 0).** If the team still wants to take the
bet, the safest form is alpha 1 with decayed CTR and a 10% item-share cap. It has the best point estimate, but it did not
clear the bar we set in advance.

## What we ran (pre-registered in phase2/concentration/PREREG.md (branch adarsh/concentration) before the run)
- Fit lane A (seeds 0,1,2) and the item CTR priors on **6 Jan only**. Offer one item for each of the 33,494 **8 Jan**
  events (history = the user's 6 Jan clicks). Candidates are built as in solution.py: 50 from the model plus the 10 most
  popular items, and the offer is the argmax of `logit(A) + alpha * logit(CTR)`. 7 Jan is never read.
- Metric: the realised 8 Jan CTR of the offered item, averaged over rows. SEs come from a paired user bootstrap (1,000
  draws). We also report within-slate AUC on the 8 Jan clicked slates.

| setting | 8 Jan CTR of offers (dV vs a0) | AUC (dAUC vs a0) | items | top-1 | top-10 |
|---|---|---|---|---|---|
| alpha 0 (shipped) | 0.095 | 0.585 | 174 | 22% | 91% |
| 0.5 plain | -0.016 +- 0.043 | +0.024 +- 0.004 | 6 | 85% | 100% |
| 1 plain | -0.012 +- 0.047 | +0.023 +- 0.004 | 3 | 91% | 100% |
| 0.5 dctr | -0.009 +- 0.047 | +0.030 +- 0.004 | 6 | 92% | 100% |
| 1 dctr | -0.005 +- 0.050 | +0.027 +- 0.004 | 3 | 97% | 100% |
| 1 dctr, cap 5% | +0.013 +- 0.017 | +0.027 +- 0.004 | 343 | 5% | 50% |
| 1 dctr, cap 10% | +0.020 +- 0.017 | +0.027 +- 0.004 | 43 | 10% | 94% |

The 8 Jan global CTR is 0.050, so every setting offers items at about 2x the average.

## Why not alpha 1
- At alpha 1 a single item takes 91-97% of rows. On 6 Jan its CTR was 12/23 = 0.52, a 4.0x lift. On 8 Jan it was
  2/22 = 0.09, a 1.8x lift. Retention of log-lift is 0.42 with dctr and 0.37 with plain, below our 0.5 bar. The
  second-ranked item went from 0.50 to 0/15. This is the winner's curse on argmax picks.
- The prior itself is useful. Ranked by 6 Jan CTR, the top 50 items keep about two-thirds of their lift (3.2x on 6 Jan,
  2.2x on 8 Jan), and AUC rises clearly (z of about 6). The trouble is that the argmax piles every row onto the one or
  two items with the noisiest high estimate (about 20 impressions each).

## Cap rule, if we ever ship it (exact)
N = number of x_pred rows, cap = floor(c * N) with c = 0.10. Process rows in order. For each row, rank all of its
candidates by the blend score and offer the first one whose running count is below the cap. If every candidate is at
the cap, offer the top one. Then add 1 to that item's count. In solution.py this needs the full ranking (not just the
top 3) and one count per item across chunks.

## Limits
- One horizon (6 Jan to 8 Jan) on the organisers' round-1 slates, not on the pooled team slates.
- Catalogue validity windows start on 9 Jan, so no validity filter was applied on 8 Jan.
- The decay effect is small inside a single fit day.
- The round-1 label check (phase2/appeal/decide_r2.py) is the better evidence when it arrives, and it should override
  this result.

Files: phase2/concentration/PREREG.md (branch adarsh/concentration), conc/eval_conc.py, conc/RESULTS.md, conc/RESULT.txt.
