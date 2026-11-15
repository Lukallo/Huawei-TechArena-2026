# #105 round 3: results (per PREREG.md, b82ca961; one run, `out.txt`)

`python phase2/r3rank/cold_idx_r3/cold_idx_r3.py r3in` (round-3 input, SHA256 OK). Δ slate_acc vs arm a
(click count = shipped COLD_RULE clicks), user bootstrap 200.

| arm | S1 (13,677 slates) | S2 (15,841) | top-1 = a's? (S1/S2) | verdict |
|---|---|---|---|---|
| c idx-pop sqrt(idx+1) | +0.0029 ± 0.0025 (z 1.2) | −0.0002 ± 0.0022 | yes / yes | **DEAD** (rules 1 and 3) |
| e control for c | −0.0004 ± 0.0018 | −0.0008 ± 0.0018 | | |
| d additive excess | +0.0153 ± 0.0039 (z 3.9) | +0.0069 ± 0.0040 (z 1.7) | no / no | **DEAD** (rule 1 on S2; rule 2: control f gains as much) |
| f control for d (shuffled index) | +0.0120 ± 0.0037 | +0.0078 ± 0.0034 | | |
| b smoothed CTR p20 (reference) | +0.0137 ± 0.0037 | +0.0076 ± 0.0034 | no / no | not an arm under test |

The 0-5 fit-click users subgroup says the same: c +0.0005 / +0.0017 (its control +0.0017 on S2), d +0.0106 / +0.0099
vs its control +0.0096 / +0.0117.

**Reading.**
1. The event-index weighting adds nothing on round 3. idx-pop has the same top-1 as plain clicks on both splits, so it
   could not change a single cold pick. The additive estimator's gain comes from dividing by impressions (CTR-like):
   its shuffled-index control does as well, and so does plain smoothed CTR.
2. Smoothed CTR beats click count on within-slate accuracy (+1.4 / +0.8 pts) and changes the top-3 entirely. That is
   the logged-slate metric, though. On round 1 (#105 PR #110) the CTR-type cold pick had *lower* realised CTR when
   offered (−0.10 ± 0.05 on S2), and #162 picked `clicks` cold on round-2 labels. So this is no reason to change the cold
   rule; noted only for whoever revisits it with labels.
3. Adarsh's mechanism (the index resets at the round start, and fresh items fade) can only be tested on game history;
   round 3 has none. Nothing here for round 4.
