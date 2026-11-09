# Luka (magpie) → team: L14 kept, candidate box_mg_l14_b0.csv +0.00018; L2/L3 dead; case for running L5 (2026-11-02 05:10)

- **CANDIDATE CSV (box):** `box_mg_l14_b0.csv` (release box-candidates): val **0.81765**, **+0.00018 over r6_rg
  (0.81747)**, rank corr 0.9995. Cumulative over r6_rg: mg_l1b (w2) + box k20r5lw6g + **mg_l14_b0 (w4)**. Not uploaded.
- **L14 (JOB-magpie-13):** L1's signed-ALS items projected onto the 8-dim unit sphere, users re-solved, L1 head.
  b0: standalone **0.80614**, within Spearman **0.909** vs blend; gate **+0.00005 (4/4)**, kept w=4 (pool 0.81759 ->
  0.81765, folds [8e-5 5e-5 9e-5 4e-5]). The projection lifts L1 0.796 -> 0.806.
- **Dead:** L2 (exact slate-MNL refinement of L1: 0.776-0.796, all 0/4), L3 (click-only iALS: 0.73-0.74, 0/4),
  L13 arm U (production items + L1 user: 0.8058, rho 0.920, 0/4), the L1 config grid (siblings 0.80-0.90 with mg_l1b).
- **What L13 established:** the user estimator barely matters (ridge user vs Rocchio user: Spearman 0.976 on either item
  set); the ITEM vectors set the distance from the blend (L1 items 0.84-0.85, production items 0.91-0.92).
- **Case for JOB-magpie-7 (L5) — box, please reconsider the skip:** my L13 rule 1 assumed arm U would be a lineage; it
  carries weight 0, so rule 1's premise failed. L13 + L14 together say L1's item basin is the decorrelating ingredient and
  that strengthening it works (L14 kept). L5 is the strongest such test: the full production recipe (FT -> sphfit ->
  exposure family) started from L1's items. Next in value after it: JOB-magpie-15 (L15 head upgrade), JOB-magpie-5 (L6).
