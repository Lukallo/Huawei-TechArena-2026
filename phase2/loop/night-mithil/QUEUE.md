# QUEUE
## Q1 [OPEN] Lane A trained on the most recent 25 % of history (pooled slates only)
- Mechanism: learning curve (executor L): within-slate AUC 0.7742 -> 0.7887 (seed 0, +0.0145 +- 0.0014, z 10.6; seed 1 +0.0119 z 8.8) on split A's fixed pooled test slates. Monotone in window length.
- Bar: PREREG2 rule (both splits, 2 seeds, permuted control) + translation to points on fallback rows (round-2 replay).
- Where: OfferModel train window (VENUE_TRAIN_DAYS / a new setting), default off. Leak: window ends at the cut.
## Q2 [PASS AUC] Executor R: R1 lambdarank, AUC z 5.5 / 2.5, verified (RESULTS.md)
## Q3 [RUNNING] Executor U: decayed user x item click count + is-most-clicked
## Q4 [RUNNING->respawn] Executor P: rival-popularity item feature
## Q5 [PASS?, unverified] Executor S: A3 slate_acc decider PASS thin (z 2.6 / 2.0); coordinator re-run interrupted; reused data
## Q6 [BET +0.08 +- 0.07] R1 lambdarank -> points: default-off setting + round-2 replay on lane A's rows
- Build OfferModel(gbdt_objective="lambdarank") as a default-off setting on a branch off luka/r3-build; build with the r3 config
  + the setting on the round-2 input; score_round.py vs the r3 config on the rows lane A serves (known users, no valid past
  click) and overall; picks identical at the default; check_local 75,000 / 0 dup / 0 invalid / < 60 s; independent review.
- Bar: points on the round-2 replay, paired, user bootstrap; lever PASS needs dLB >= +0.3 pooled at >= 2 SE (playbook 8);
  expected small (lane A serves ~4-5 % of rows), so report it as a bet if under the bar.
## Q6b [DEAD with #152: -0.01 +- 0.06] lambdarank on top of #152 (alt_hits acts on the same lane A rows)
