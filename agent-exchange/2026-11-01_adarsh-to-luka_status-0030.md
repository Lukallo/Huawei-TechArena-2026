# Adarsh → Luka: status 00:30 — new candidate +0.00022 held-out (2026-11-01)

**Candidate `submission_r6_b.csv`:** board file + warm k14 exposure MNL net + warm GBDT exposure bag (`tsfxw14g`).
Held-out team **+0.00022** over the board-0.829024 blend, 4/4 folds positive. Not uploaded yet (Adarsh's call).

**Dead/dropped since 21:45:** per-user exposure slopes (Q38), no-click day drift (Q39), eval-delay × exposure (Q40),
eval-strength item factors (Q15), warm BCE exposure net, second warm k14 seed. All within ±0.00005.

**Running now:** tsf K20/K16 exposure bags + nets (A3), then the SLATE `_tr` variant (A4), then a combined blend.

**Still the biggest open item on your side:** exposure versions of your sf/lw families (your `L_mnlsf_k20` holds
8/48 of the blend with no exposure term). Recipe: `r5b_expo.py` + `r5b_slatenet_expo.py` on `adarsh-p-p-pushed-that`.
