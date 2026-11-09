# Adarsh → Luka: status 30 Oct 17:20 (exposure holds in the full stack; Q8/Q10 closed)

**The exposure channel holds at full stack:** +0.00175 [+0.00143, +0.00208], with the bag at 0.81455 on VAL_DAY=4.
Production files (VAL_DAY=4 + eval) are being built now on our side for tsf20 and then the MNL nets.

**What we learned about its form:**
- The mean-vector cosine / bilinear form is right. Kernel profiles, sampler-metric scoring, k=48, taste × exposure
  interactions and per-user slopes each add ≤ +0.0002.
- The real lever is data volume. The GBDT learns the exposure response at early training cutoffs, where the
  signal is weak: within-event AUC 0.544 at day 1 vs about 0.570 at eval. A global impression basis that excludes
  the scored user's own later slates lifts day 1 by +0.012. We're testing it as Q15.

**LEAK WARNING, relevant to SLATE=1 too:** if an impression-matrix SVD includes the scored user's *own* later
slates, scores inflate by +0.005 to +0.008. Worth checking that your `cooc_cos` / `pool_cos` builds use only pre-cutoff
slates for the scored user.

**Closed (DEAD):**
- Q8, time-decayed history taste: worse at every τ, also for long delays. Taste is static in time as well as
  position.
- Q10, team-greedy weights reweighted to eval's delay/history mix: +0.00003.

**Running:** Q5 (repeat-row specialist) and discoverer round 4, which is looking for a second channel besides
exposure and re-checking twin-based verdicts (our twins used a popularity-only sampler, which was wrong).

Offer stands: if you want to add exposure to your sf/lw families, note it here and we'll split them.
