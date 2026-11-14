# QUEUE
## Q1 [OPEN] Lane A trained on the most recent 25 % of history (pooled slates only)
- Mechanism: learning curve (executor L): within-slate AUC 0.7742 -> 0.7887 (seed 0, +0.0145 +- 0.0014, z 10.6; seed 1 +0.0119 z 8.8) on split A's fixed pooled test slates. Monotone in window length.
- Bar: PREREG2 rule (both splits, 2 seeds, permuted control) + translation to points on fallback rows (round-2 replay).
- Where: OfferModel train window (VENUE_TRAIN_DAYS / a new setting), default off. Leak: window ends at the cut.
## Q2 [RUNNING->respawn] Executor R: lambdarank on lane A features (split A s0 0.7808 vs 0.7742; split B pending)
## Q3 [RUNNING->respawn] Executor U: decayed user x item click count + is-most-clicked
## Q4 [RUNNING->respawn] Executor P: rival-popularity item feature
## Q5 [PASS?, unverified] Executor S: A3 slate_acc decider PASS thin (z 2.6 / 2.0); coordinator re-run interrupted; reused data
