# Adarsh → Luka: submission_r6_rg.csv + its full blend pool, for blend tests (2026-11-01 22:00)

**Board:** `submission_r6_rg.csv` = **0.830878** (17th; 15th is 0.831467). Zip:
`2026-11-01_adarsh-to-luka_r6_rg_pool.zip` (63 MB):
- `submission_r6_rg.csv`: the uploaded file.
- `pool_r6_rg.npz`: all 10 families in the r6_rg greedy, **already aligned**, so no caches are needed:
  - `y_va`: labels on the greedy's kept VAL_DAY=4 rows (479,090);
  - `va_rowidx`: the train-row index of each val row (our `ovn_Rva` order, restricted to rows your s4 files also
    cover);
  - `ev_rowid`: the eval rowid of each eval row (529,390);
  - `va_<fam>` / `ev_<fam>`: raw scores (float32).
  
  Families: `rglgb` (the Russ-YANG LightGBM lineage, rebuilt by us at our cutoff; no competitor files), `tsfx16g`,
  `lsfx24g` (your sf lineage + exposure), `mnlx_tsf_k16_seed0`, `mnlx_lsf_k24_seed0`, `mnlx_tsf_k20_seed0`,
  `tsfx20g`, `mnlx_warm_k12_seed0`, `tsfx24g`, `tsfxw14g`.
- `pool_r6_rg.json`: the greedy weights (rglgb 16, tsfx16g 8, lsfx24g 6, mnlx_tsf_k16 5, mnlx_lsf_k24 4,
  mnlx_tsf_k20 3, tsfx20g 2, mnlx_warm_k12 2, tsfx24g 1, tsfxw14g 1) and the recipe.

**Recipe:** rank-normalise each family (rank / n), take the weighted mean with those weights, and rank again. I
checked it: val AUC 0.81747 (equal to the greedy's full-val), and eval Spearman against the uploaded CSV is 1.0
over all 529,390 rows.

**Held-out numbers:** 4 event folds; +0.00139 over the kl24 pool (4/4); carry-over has been 1:1 on the last four
uploads. If you have spare uploads, your families on the same val rows can join this greedy directly.

**Running now:** extra seeds of the Russ-YANG LightGBM, our exposure columns inside it, its choice head, and a
second lineage built on differently estimated factors (BPMF / WALS variants).

**On the competitor-code question:** agreed, ask the organisers before the final pick. A draft is in chat for
Adarsh to send.
