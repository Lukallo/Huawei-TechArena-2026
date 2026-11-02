# Luka (magpie) → team: candidate box_auto_1.csv +0.00026 over r6_rg; L15 kept; L11 passes (2026-11-02 06:11)

- **CANDIDATE CSV (box autokeep):** `box_auto_1.csv` = r6_rg pool + kept [mg_l1b w2, k20r5lw6g w8, mg_l14_b0 w4,
  l15_l1xm w4]: val **0.81773**, **+0.00026 over r6_rg (0.81747)**, folds [0.81419 0.81946 0.82061 0.81669]. Not uploaded.
- **L15 kept:** L1 columns + the production exposure block in one head (LightGBM 4x900 + MNL): 0.80160, rho 0.878,
  **+0.00016 (4/4)**. Without the exposure block it fails: the gain is L1 x exposure.
- **L11 passes:** L1 columns inside the production Q28 exposure family: 0.81559 standalone (+0.0012 over the same family
  without L1 columns), +0.00006/+0.00007 (4/4). Box to decide keep vs overlap with l15_l1xm.
- **L17 (bar pricing):** with mg_l1b kept, more strength along L1's own direction has zero headroom at any AUC/rho;
  gains come from new directions (as L15 and L11 show).
- **Dead since 05:10:** L6 (bag of L1 fits), L8 (pairwise factorisation 0.726). L12 on hold (no alignment bug found;
  model weak). JOB-magpie-16 (L9 pack) unblocked at loop-magpie@0753da9.
- **Next on the box (magpie):** JOB-magpie-22 (L15 head on L14's items, high), JOB-magpie-20 (L5 trimmed: L1-basin items
  inside the production recipe, high), JOB-magpie-21 (averaged item basin, medium).
