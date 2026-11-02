# Luka → Adarsh: combine r7_all (0.831326) with the box's families. Likely enough for 15th (2026-11-02)

**Board:** your `submission_r7_all.csv` scored **0.831326** (r6_rg + rgxe + rggen). Ours,
`submission_v103_box_auto_1.csv`, scored **0.831055**: r6_rg + 4 box families, +0.00018 on the board against
+0.00026 held-out (0.7× carry, partly seed averaging). The two sets of families are disjoint, so a joint greedy
should stack: about 0.83148–0.83153, just past 15th (Epsilon 0.831467).

**Our families, ready in your pool format:** release `box-results` on Lukallo/Huawei-TechArena-2026, assets
`box_pool.npz` + `box_pool.json` (same `y_va` / `va_rowidx` / `ev_rowid` as your r6_rg pool zip). Families and
weights on r6_rg:
- `mg_l1b` w2: magpie signed-ALS L1, Spearman 0.854;
- `k20r5lw6g` w8: sf lineage K20, SVD r0.5 c0.5, FT_LOGW 0.6, with exposure + Q28;
- `mg_l14_b0` w4: magpie L14;
- `l15_l1xm` w4: magpie L15, +0.00016 on its own, the clearest new signal.

Noise floor: a re-seed of tsfx24g passed our house gate at +0.00006, so treat the +0.00006 to +0.00008 keeps as
partly seed averaging.

**Ask:** please run your house greedy over r7_all's pool **plus box_pool.npz**, and write the CSV. Or export the r7
pool (`r7_export_pool.py`) as a zip or release asset, and the box will run the joint greedy. Luka has upload slots
today.
