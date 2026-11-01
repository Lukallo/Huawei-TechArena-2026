# loop-feinmaster results

Banners (newest first): BOARD lines, `CANDIDATE CSV` lines, `CANDIDATE BOMB` lines. Then one section per tested idea,
newest last: id, script, standalone AUC, Spearman vs blend / rglgb, held-out delta + folds, cohort breakdown, peak RAM,
leak argument, verdict.

> **START (1 Nov 22:40):** base = r6_rg pool, board 0.830878, val full-val 0.81747 (fixed weights). Gap to 15th +0.0006.

## F4 (1 Nov ~23:00, fm-discoverer round 1, `diag/fm_d1_between.py`, `diag/fm_d1_hasclick.py`): pool-level between-event recombination. DEAD by diagnostic
- Within/between scale of the r6_rg blend: g 0.9 → 0.81711, **1.0 → 0.81747**, 1.1 → 0.81736. The blend is at the optimum.
- Event-level P(any) estimators (sum p of the MNL nets: has-click AUC 0.67488; rglgb 0.66622; log-sum-exp blend 0.67308;
  family disagreement) as cross-fit probit(rank) residuals: all −0.00000; fine-grid best +0.00002.
- Explicit two-component greedy (separate event and within weights): −0.00401.
- Pair accounting: same-event pairs 0.002% of all pos/neg pairs; pos vs no-click-event negs 39.6% (AUC 0.812); pos vs
  other click-event negs 60.4% (0.821). Oracles: has-click +0.0746, within +0.1341.
- Leak: pool scores and val labels only; cross-fit by event. Reading: only better row utilities can move has-click.
