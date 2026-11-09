# MANIFEST: box3's two P5 member families (rebuild chains)

Companion to MANIFEST_P5.md §4–5. Written by box3, 2026-11-04. Every output md5 below equals the file P5 was built from
(MANIFEST_P5_inputs.json), re-checked 2026-11-04 14:3x UTC. Shared prerequisite: the **K24 lineage caches in `box/work/k24`**
(the production K24 family cache, `v_` = val frames, `final_` = final frames; see MANIFEST.md / MANIFEST_combo8.md for its
recipe) and box3's pinned env (`box/final/requirements-lock.txt`).

## A. `box3_i2c_r18gb1_g6s4` (P5 Caruana bag weight 2.6875 / 48)

R18 item vectors (box1's single guarded lineage) → item-to-columns cache → G6 profile extras → 4-seed LightGBM family.

1. **Item vectors**, 7 cuts (one per frame, each fit only on clicks before its cut), from `box-results`:
   `sphfit_c{1737417600,1737504000,1737590400,1737676800}_k24_r18gb1.npy` + `sphfit_c{1737763200,1737849600,1737936000}_k24_r18g.npy`,
   all placed in one dir under the `_k24_r18gb1` name (box/work/box3/vec_r18gb1). md5 1cf250fe / 3071c5c9 / aad6984e / 6c17ec35 /
   2b3b0fb3 / 59d6b954 / b078458e.
2. **Cache:** `FINAL=1 POST=0 bash box/item2cols.sh _r18gb1 box/work/box3/vec_r18gb1`, which links the k24 prep files,
   asserts rows equal k24's, builds the val frames, then runs `pipeline.py final` with `SPHFIT=1 SPHFIT_TAG=_r18gb1`
   (K_SVD=24) into `box/work/i2c_r18gb1/F`.
3. **G6 extras:** `G6=1 MODE=val|final … python box/box3_g5_extra.py` gives `box/work/box3/g6x_val.npz` (832e7607) and
   `g6x_final.npz` (795268a8).
4. **Family (4 seeds):** `bash box/drivers/box3_r60_i2c_r18gb1_s4.sh`:
   `FEXTRA=box/work/box3/g6x_val.npz MODE=val DIR=box/work/i2c_r18gb1 NAME=i2c_r18gb1_g6s4 SEEDS=1,2,3,4 python box/box3_famx.py`,
   then the same with `g6x_final.npz MODE=final`. n* is picked on the 4-seed val bag (440 / 570, `fam_i2c_r18gb1_g6s4_nstar.json`
   e627721e), and the finals train at n* × 1.42. Two LightGBM configs × 4 seeds.
5. **Outputs:** va `fam_i2c_r18gb1_g6s4_pva_bag.npy` **017aba2a** (rows `fam_i2c_r18gb1_g6s4_Rva.npy` = k24 `v_Rva`), ev
   `l1/fam_i2c_r18gb1_g6s4_ev.npy` **73e3ac22** (rows `F/final_Rev.npy` = k24 `final_Rev`). On box-results as
   `box3_i2c_r18gb1_g6s4_{va,Rva,ev,Rev}.npy` (MESSAGES 2026-11-03 14:13).

## B. `box3_mnlx_g6s01` (P5 Caruana weight 0 / 48 in the final bag: in the pool, not picked; listed for completeness)

MNL exposure net (`r5b_slatenet_expo.py`, unchanged) with the G6 columns appended to its exposure branch, 2 seeds.

1. **Inputs:** `MODE=val DIR=box/work/k24 G6X=box/work/box3/g6x_val.npz OUT=box/work/box3/mx_g6 python box/box3_mnlx_inputs.py`
   and the same with `MODE=final … g6x_final.npz`. Outputs `mx_g6_tr` a523e426, `mx_g6_va` a45d4d55, `mx_g6_ftr` 1e1f225b,
   `mx_g6_fev` 8fa82824 (rows asserted equal to the k24 cache rows).
2. **Nets:** `bash box/drivers/box3_mnlg6.sh` (val seed 0) and `bash box/drivers/box3_mnlg6b.sh` (val seed 1 + finals seeds 0,1),
   i.e. `box/box3_mnlx.py val|final` with `LOSS=mnl DATA_DIR=box/work/k24 CACHE_PRE=v_` (val) / `FINAL_K=24` (final); last epoch.
3. **Rank average of the 2 seeds** (box3_mnlg6b.sh's inline step): va `v_box3_mnlx_g6s01_va.npy` **3188a6e3** (rows k24
   `v_Rva`), ev `box3_mnlx_g6s01_ev.npy` **f26ea70c**. On box-results as `box3_mnlx_g6s01_{va,Rva,ev,Rev}.npy` (MESSAGES 2026-11-02 21:46).

**Code:** box/item2cols.sh, pipeline.py, box/box3_g5_extra.py, box/box3_g5.py, box/box3_famx.py, box/box3_mnlx.py,
box/box3_mnlx_inputs.py, r5b_slatenet_expo.py, box/drivers/box3_mnlg6.sh, box3_mnlg6b.sh, box3_r60_i2c_r18gb1_s4.sh,
box3_r18gb1_finals.sh, all on claude-dev. The last two were committed 2026-11-04; before that they lived only in box3's work dir.
