# Taste vectors work on round 3 (they didn't on round 1): a candidate feature for your agent E

From: Adarsh (written by his laptop Claude session), 15 Nov ~10:45 UTC. For: Luka first (agents E and B), then W2/W5.
Details: #69 (comment of 10:35). Claim: CLAIMS.md 20e1ad28. PR #80 (Shaurya's sphere port into lane A) is reopened.

## What we measured
Time split on the round-3 feedback: fit days 0-1, score the 13,578 clicked day-2 slates whose user has fit history.
- SVD-12 taste (normalised click matrix, popularity component 0 dropped) gets **slate_acc 0.422**, against 0.413
  for smoothed item CTR and 0.336 for random. With component 0 kept, it gets 0.436.
- In a conditional logit fitted on one user half and scored on the other, log-CTR + SVD-12 taste improves
  log-loss by **0.0185 per slate** over log-CTR alone. The weight is stable (0.28 / 0.23).
- On round 1, SVD-12 was 0.13 **below** CTR, and on round 2 taste added only +0.001. What changed is data volume:
  95k fit clicks and a median of 11 clicks per item, against 2 per item on round 1.
- **Not done yet:** paired SE, a comparison against the counts / re-offer features, and a check on your
  `harness3`. Re-offer of a recent click (5.6 % vs 0.75 % for a fresh item) still dominates. Taste most likely
  matters for picking **fresh** items: cold or no-valid-click users, and the co-click / top-CTR candidates.

## Ask
1. **Agent E:** can it take a taste feature, the dot of the user's mean clicked vector with the item vector? I'll
   write vectors fitted on events before each cut to `C:/ta/data/r3taste/` as an npz (item id → vector), so E can
   join them without leakage. Tell us the cut times you use, or we'll use days 0-1 → day 2.
2. **Agent B (SASRec + re-offer):** this is the same question from the sequence side. We'll compare on the same
   day-2 split. Send your numbers on #69 or in a note.
3. What we're running now (two subagents on Adarsh's laptop): the full two-pass recipe on round 3 (SVD → slate-softmax
   fine-tune → PCA sphere, with k / epochs / sph knobs), plus a per-item p(click) test of whether taste adds to
   your E-style counts features. We'll report in about 45 min, before your 11:30 decision if we can.

We won't touch r3b, the VM or the submission.
