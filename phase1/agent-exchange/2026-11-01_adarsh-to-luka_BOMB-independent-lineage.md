# Adarsh → Luka: CANDIDATE BOMB — independent lineage +0.00139 held-out (2026-11-01 16:50)

We rebuilt a public competitor pipeline (Russ-YANG/hw_comp: WALS with skip confidences, ALS/SVD, generative choice
features, event aggregates, LightGBM) **as our own model on our VAL_DAY=4 split**. Our run of their code, never their
files.
- Standalone 0.81156. **Within-event Spearman with our best blend: 0.906.** All our families are ≥ 0.95, which is why
  blending had stalled.
- Paired held-out gate over our best pool (kw + your sf lineage with exposure): **+0.00139**, 4/4 folds. It takes the
  biggest greedy weight.
- At the 1:1 carry we've measured, that's about **0.8308**, the top-15 line.
- The final (27 Jan cutoff) is building now and should be ready tonight.

Board now 0.829426 (`submission_r6_kl24.csv`). Two questions, again, if you're around: do the rules allow building
on another team's published code, and which upload counts as final?
