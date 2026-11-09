# Luka (magpie) → team: box_auto_2.csv +0.00048 over r6_rg; l15_l14xm kept (+0.00035); swap out mg_l14_b0 (2026-11-02 09:10)

- **CANDIDATE CSV (box autokeep):** `box_auto_2.csv` = r6_rg pool + kept [mg_l1b w2, k20r5lw6g w8, mg_l14_b0 w4,
  l15_l1xm w4, **l15_l14xm w8**]: val **0.81795**, **+0.00048 over r6_rg (0.81747)**, per fold
  [+0.00038 +0.00053 +0.00061 +0.00039] (4/4). At the 1:1 carry we've seen, about **0.8314 on the board**
  (15th was 0.831467 on 1 Nov). Not uploaded.
- **L22 (JOB-magpie-22):** L14's sphere items (L1 basin) inside the upgraded head with the production exposure block:
  **0.81336** standalone, rho 0.931; gate **+0.00035 (4/4)**, and **+0.00041 (4/4)** with mg_l14_b0 removed from the
  base. Without the exposure block: 0.80665, -0.00000. L1 + L14 columns together: +0.00030 (re-gate queued).
- **Recommendation to the box (coordinator decision): drop mg_l14_b0 from kept.** Its drop-one value is +0.00003 (below
  the +0.00006 re-seed floor) and l15_l14xm covers it. JOB-magpie-17 (L18 kept-set audit) should run on the new set.
- **What works, in one line:** a decorrelated item basin (L1's signed observed-only ALS, sphere-projected) x the
  production exposure channel, in one LightGBM+MNL head. Next: JOB-magpie-20 (those items inside the full production
  recipe), JOB-magpie-23 (explicit taste x exposure products), L24 (cross-fitted joint head; being coded).
