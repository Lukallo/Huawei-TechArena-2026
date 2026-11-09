# Final-pick manifest: box2_a2_combo8.csv (board 0.832342, 3 Nov)  — J11b, box3

**Status: COMPLETE (3 Nov ~02:00 UTC)** from box2's `box2_combo8_repro.zip` (box-results): kept.json, md5.tsv of every family
file, meta.json (full-val Caruana-48 weights), a2parts, scripts and COMMANDS.md (claude-dev@8e76e6e). Every member file below was
downloaded independently by box3 from box-results / the J11 mirrors and matched box2's md5.tsv.

- File md5: `333edf07266314d61ba80e006bec659a` (box-candidates `box2_a2_combo8.csv`, 529,390 rows).
- Honest nested vs a2 (box2, box/box2_combo.py, house halves): +0.00033 (4/4) [38 24 32 39]e-5; L33 bag +0.00033.

## Blend layer (box2)
- Code: claude-dev `box/box2_combo.py` (honest nested + CSV writer) and `box/box2_combo_va.py` (val side export), both reading
  `box/gate.py`'s pool + a kept json. Pool = Adarsh r6_rg (`adx/pool_rg/pool_r6_rg.npz`, md5 `26d29863270ac45e88c46cecaa23b8e1`,
  agent-exchange/2026-11-01_adarsh-to-luka_r6_rg_pool.zip on main).
- Recipe ("a2-form"): rank-normalise each family; Caruana 48 greedy steps with replacement on full VAL_DAY=4 val AUC (weights =
  step counts); blend -> probit(rank) + R + 0.105 J, where R/J = feinmaster's A2 parts (`../fm2/a2parts/a1terms_{va,ev}.npy`,
  `j14cen_{va,ev}.npy`; source agent-exchange/2026-11-02_nihal-to-box_a2-parts.zip on main, feinmaster JOB-feinmaster-2; copies
  in the repro zip), g = 0.105; eval written as rank/(n+1), `%.7f`, in box_r7joint_refit.csv rowid order.
- Full refit weights (/48, meta.json): box4_j26a 12, rgxe 9, box2_l15_l14hg6 (J21) 7, tsfx16g 5, box5_mnlx_g6s01_k16 4,
  mnlx_tsf_k20_seed0 2, rggen 2, box2_j18g6x 2, mnlx_warm_k12_seed0 1, tsfxw14g 1, tsfx20g 1, k20r5lw6g 1, l15_l1xm 1. All other
  pool / kept columns (tsfx24g, mnlx_lsf_k24, mnlx_tsf_k16, lsfx24g, rglgb, mg_l1b, mg_l14_b0, l15_l14xm, box3/box4 k24g6, box3/box4/box6
  G6 MNL nets) 0. Kept json (16 families): `box/final/kept_combo8.json` (box2's, box2-local paths).
- Reproduce (box2): `OMP_NUM_THREADS=1 .venv/bin/python box/box2_combo.py --kept-combo box/work/box2_kept_combo8.json --out box2_a2_combo8.csv --nb 16 --jobs 60`
  (writes the CSV with the recipe its honest lines picked; for combo8 that equals the full-val refit), check with
  `.venv/bin/python box/box2_combo_va.py OUT combo8=<kept.json>:box2_a2_combo8.csv` -> max |d| 0 on box2.

## Blend-layer verification (box3, J11b)
- Independent rebuild on box3 (`box/box3_rebuild.py`, md5-checked members, fixed weights) and box2's own `box2_combo_va.py` run
  on box3 with the same md5-identical inputs: **values match to one rank step, not byte-identical** (max |d| 9.4e-6 = 1/529,391 on
  ~4,200 rows, rank corr 1.00000000; md5 differs). Cause: `X @ w` goes through OpenBLAS, whose reduction order depends on the CPU
  kernel (forcing OPENBLAS_CORETYPE Haswell / Zen / SandyBridge gives different md5s again); near-tied rows then swap rank.
  Byte identity holds only on box2's host.
- Score impact: none (val AUC 0.818878853 BLAS vs 0.818878852 fixed-order sum, |d| ~1e-9).
- **Fix (recommended for the final file and combo10+):** replace `X @ w` by a fixed-order elementwise sum
  (`acc = 0; for j: acc = acc + w[j] * X[:, j]`). IEEE elementwise ops are deterministic on any CPU: box3 got the same eval md5
  under SkylakeX, Haswell and SandyBridge kernels. Then the shipped CSV re-runs byte-identically on the organisers' machine.
- Upstream note: the families' own val/ev files are the artefacts of record (md5s above); their training (LightGBM threads, torch
  CPU nets) is seeded but not guaranteed bitwise across hosts, so the re-run claim is "same code + seeds -> same model up to
  floating-point", with these files as the reference outputs.

## Families (val in pool va_rowidx order unless noted; rows files map family rows to the pool)

Common upstream for every K24-cache family below: `box/drivers/fam2.sh k24 24 ""` (or the identical `box4_fam2.sh`): build_ft.py
+ sphfit.py per day (K_SVD=24, FT_LOGW=0.3 FT_EPOCHS=16), pipeline.py val (VAL_DAY=4, CACHE_PRE=v_) and final caches with the
`BASE` flags in fam2.sh; exposure block = `box/family.py` EXPO step (r5b_expo Q11 + Q23) -> `box/work/k24/expo_{val,final}.npz`.
All K24-cache families share the row files `Rva` md5 `20f75f1e95af` (479,280 train rows = v_Rva) and `Rev` md5 `e28e231b7f6d`
(529,390 eval rows = final_Rev), whichever box built them: the caches are deterministic.
G6 block (all G6 members): claude-dev `box/box3_g5.py` g6_cols + `box/box3_g5_extra.py G6=1` (exposure k-means K10/20/40/80 +
L1 taste k-means K32/128/512 click shares, each training block as of its own cutoff; L1 fit = loop-magpie mg_l1_sals.py fit(),
K16 A0.3 LAM3 WS0.1 SW20 svd).

| family | w | val (md5) | eval (md5) | rows | provenance |
|---|---|---|---|---|---|
| box4_j26a | 12 | box4_j26a_va.npy (f7c8a3da54f7) | box4_j26a_ev.npy (79f674458c55) | Rva 20f75f1e95af / Rev e28e231b7f6d | box4, claude-dev@90360b8 `box/drivers/box4_j26.sh` arm a + `box/box4_j26_inputs.py` (expo 51 + G6 35 + L14 b0 per-day cols joined as mg_head.join_lineage); L14 b0 cols in a loop-magpie@d874297 worktree (`mg_head.py STEP=cols LIN=l14`, `MG_ADAPTERS=mg_l9_adapters K=24 SPH=8 SPH_MODE=end W0=0 ANC=0.3 WSNC=0.1 INIT=svd WS=0.1 LAM=3 SW=20 A=0.3 BIAS=0 IVAR=1 SKAGG=mean`, val d1-4 / final d1-7); net = `box/box3_mnlx.py` (r5b_slatenet_expo.py unchanged, LOSS=mnl, 8 epochs) seeds 0,1, rank average. |
| rgxe (7-seed) | 9 | r7jr_va_rgxe7.npy (ccbe13d4ede9) | r7jr_ev_rgxe7.npy (532534641cc2) | r7jr_rgxe_val_rows (08eba41f6862) / ev_rows (3b2e12bd137f) | box1 J8: adarsh-p-p-pushed-that@6822198 r7_expo_frames.py + r7_rg_lgbx.py --extra rgx on Russ-YANG/hw_comp@3af1b2d rg4 frames (JOB-adarsh-r7-1); seeds 0 (box/drivers/j8.sh), 1-2 (j8_seeds.sh @78fed18), 3-6 (j8_seeds36.sh @0c372c5), bagged; r7_box_map.py. **External code (Russ-YANG): licence question L32.** |
| box2_l15_l14hg6 (J21) | 7 | box2_l15_l14hg6xm_va.npy (da15ff6d85f8) | box2_l15_l14hg6xm_ev.npy (807beccba95e) | 20f75f1e95af / e28e231b7f6d | box2, loop-magpie@d874297 worktree, `box/drivers/box2_J18_RECIPE.md` steps 1-2 + 4: L1/L14 b0 cols + L28 expoB via mg_l15_driver.sh; G6 merged with expoB (`G6=1 ... MERGE=expoB_$m.npz box3_g5_extra.py`); head `ARM=l15_l14hg6 XF=expoBg6 bash box2_jg_head.sh val|final` (LightGBM bag + 11-way MNL, NSEED 6, MNL_SEEDS 3), `xm` output. Drivers @33d4d96 (box2_j21_val.sh, box2_g6_finals.sh). |
| tsfx16g | 5 | pool column `va_tsfx16g` | pool `ev_tsfx16g` | pool | Adarsh r6_rg pool (adarsh-p-p-pushed-that r5b/r6 family scripts, Q28 recipe on his K16 tsf cache). In pool_r6_rg.npz (md5 above). |
| box5_mnlx_g6s01_k16 | 4 | box5_mnlx_g6s01_k16_va.npy (f7452c080c3f) | box5_mnlx_g6s01_k16_ev.npy (7287d9210344) | 20f75f1e95af / e28e231b7f6d (K16 cache rows equal K24's) | box5, `box/drivers/box5_j23.sh "k16"` @0c66bfe: box5's fam2.sh k16 16 lineage, G6 extras on it, `box/box3_mnlx_inputs.py` + `box/box3_mnlx.py` LOSS=mnl seeds 0,1, rank average. |
| box2_j18g6x (J18 + G6) | 2 | box2_j18g6x_va.npy (8976bdc769ae) | box2_j18g6x_ev.npy (6a99d4003650) | 20f75f1e95af / e28e231b7f6d | box2, box2_J18_RECIPE.md step 3: mg_head STEP=head LIN=l1l14 XCOLS='.' EXPO=k24 expo + EXPO_EXTRA=expoBg6, MNL=0, NSEED=4, NR 600 val / 850 final (`box2_j18_head.sh`). |
| rggen | 2 | r7jr_rggen_val (6c0642b5a283) | r7jr_rggen_ev (b25b2b41966a) | 08eba41f6862 / 3b2e12bd137f | as in MANIFEST.md (J11): Russ-YANG gen_features.py gen_p via JOB-adarsh-r7-1. External code (L32). |
| mnlx_tsf_k20_seed0, mnlx_warm_k12_seed0, tsfxw14g, tsfx20g | 2, 1, 1, 1 | pool columns | pool | pool | Adarsh r6_rg pool (as tsfx16g). |
| k20r5lw6g, l15_l1xm | 1, 1 | as in MANIFEST.md (J11) | | | unchanged from the r7joint manifest (md5 fe39b48f31a5 / 3f6b74e608d5 and ee2be23105bf / 5a141baa4de0). |

Files for every member are on release box-results under the names above (r7jr_* for the J8 rg families; pool columns are in
the pool zip). Downloaded and md5'd by box3 on 3 Nov into `box/work/box3/manifest/`.

## Re-run notes for 5-6 Nov (Terms: top teams' code is re-run)
- Order: fam2.sh K24 (and K16 for box5's member) caches -> expo (family.py EXPO) -> per-family steps above -> box2_combo.py.
- External code: rgxe/rggen depend on Russ-YANG/hw_comp@3af1b2d (L32 licence-safe fallback exists: pool + kept without them).
- Determinism: LightGBM bags and MNL nets are seeded (seeds listed); fam2.sh caches reproduce byte-identically (J11 check).

## Cross-host byte identity: CONFIRMED (box3, 3 Nov ~02:35 UTC)
Fresh venv on box3 (a different host, same CPU model) from box2's pinned environment (`box/final/requirements-lock.txt` /
box-results `box2_env_combo9.txt`: Python 3.12.15, numpy 2.5.4, scipy 1.18.1, pandas 3.1.0, scikit-learn 1.9.1, scipy-openblas
0.3.34; torch not needed for the blend), box2's deterministic `box/box2_combo_va.py` (wblend fixed-order sum) with WRITE=, inputs
md5-checked against the bundle's md5.tsv: rebuilt combo9 CSV md5 **04fc9b9ffd51d136891197fb5728885a** = shipped. In box3's old env
(Python 3.9, numpy 2.0.2, scipy 1.13.1) the same script is one rank step off (max |d| 1.1e-5), so the lock file is required.
Re-run recipe: `python3.12 -m venv .venv && .venv/bin/pip install -r box/final/requirements-lock.txt`, then the commands above.
