# Final-pick manifest: box2_a2_combo9.csv  — J11b, box3 (3 Nov ~02:15 UTC)

Source: box2's `box2_combo9_repro.zip` (box-results; claude-dev@dc4d422). Shared members, pool, blend recipe, cache recipes and the
cross-host note are as in **box/final/MANIFEST_combo8.md**; only the differences are listed here.

- File md5: `04fc9b9ffd51d136891197fb5728885a` (box-candidates `box2_a2_combo9.csv`, 529,390 rows). In-sample val 0.81893.
- Kept json (18 families): `box/final/kept_combo9.json` (box2-local paths; files on box-results under their own names).
- Full refit weights (/48): rgxg6 9, box5_j26k16a 8, box4_j26a 7, box2_l15_l14hg6 6, tsfx16g 3, tsfx24g 2, mnlx_tsf_k20_seed0 2,
  k20r5lw6g 2, rggen 2, box2_j18g6x 2, mnlx_tsf_k16_seed0 1, mnlx_warm_k12_seed0 1, tsfxw14g 1, tsfx20g 1, l15_l1xm 1.
  rgxe is out (replaced by rgxg6); box6_j26k20a and the G6 MNL nets / G6 GBDT families are in the kept json at weight 0.
- Reproduce (box2): `OMP_NUM_THREADS=1 .venv/bin/python box/box2_combo.py --kept-combo box/work/box2_kept_combo9.json --out box2_a2_combo9.csv --nb 16 --jobs 60`;
  check `box/box2_combo_va.py OUT combo9=<kept.json>:box2_a2_combo9.csv`.

## New members
| family | w | val (md5) | eval (md5) | rows | provenance |
|---|---|---|---|---|---|
| rgxg6 | 9 | box1_rgxg6_va.npy (9479d457f2ab) | box1_rgxg6_ev.npy (fe3d1ca3453a) | Rva 08eba41f6862 (= pool va_rowidx) / Rev 3b2e12bd137f | box1 J24: G6 block (box3_g5.py g6_cols as of each rg4 frame cutoff) appended to rgx (our exposure cols) inside the Russ-YANG LightGBM (r7_rg_lgbx.py --extra, adarsh-p-p-pushed-that@6822198 on Russ-YANG/hw_comp@3af1b2d rg4 frames), 7 seeds bagged. **External code (L32).** |
| box5_j26k16a | 8 | box5_j26k16a_va.npy (8b63b86be826) | box5_j26k16a_ev.npy (994266109ed3) | 20f75f1e95af / e28e231b7f6d | box5 J26 K16 arm a: box/drivers/box5_j26k16.sh (@154b87c, from box4_j26.sh): box5's fam2.sh k16 16 caches, L14 b0 per-day cols (loop-magpie@d874297 mg_head STEP=cols, K=24 b0 config joined onto the K16 rows), G6 extras, box3_mnlx.py LOSS=mnl seeds 0,1, rank average. |

## Blend-layer verification (box3)
box2's `box2_combo_va.py` run on box3 with md5-identical inputs (all 18 families matched md5.tsv): Caruana weights identical to
box2's; eval max |d| 1.1e-5 (one rank step), rank corr 1.00000000; **not byte-identical across hosts** (BLAS reduction order, as
for combo8). Fix agreed (laptop 01:42): fixed-order elementwise sum; box2 rebuilds combo9 with it, box3 then re-verifies here.

## Cross-host byte identity: CONFIRMED (box3, 3 Nov ~02:35 UTC)
Fresh venv on box3 (a different host, same CPU model) from box2's pinned environment (`box/final/requirements-lock.txt` /
box-results `box2_env_combo9.txt`: Python 3.12.15, numpy 2.5.4, scipy 1.18.1, pandas 3.1.0, scikit-learn 1.9.1, scipy-openblas
0.3.34; torch not needed for the blend), box2's deterministic `box/box2_combo_va.py` (wblend fixed-order sum) with WRITE=, inputs
md5-checked against the bundle's md5.tsv: rebuilt combo9 CSV md5 **04fc9b9ffd51d136891197fb5728885a** = shipped. In box3's old env
(Python 3.9, numpy 2.0.2, scipy 1.13.1) the same script is one rank step off (max |d| 1.1e-5), so the lock file is required.
Re-run recipe: `python3.12 -m venv .venv && .venv/bin/pip install -r box/final/requirements-lock.txt`, then the commands above.
