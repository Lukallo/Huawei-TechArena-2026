# MANIFEST: P5 (`box2_PROBE_P5.csv`), the counted submission

J31 (J11b) for P5. Written by box3, 2026-11-04, for the organisers' re-run of top teams' code (5–6 Nov).

**Why P5:** the portal ranks private on our **best-public** submission (SHIPSHEET_P7_P8.md, selection policy). P5's public
0.832783 is our best; every later upload scored lower (P9 0.832744, P10 0.832735, P6 −16e-6 vs P5). So P5 is the file that counts.

| | |
|---|---|
| CSV | `box2_PROBE_P5.csv`, release `box-candidates` |
| md5 | `c38dfb6fe6379471499a83dc4b1747fb` (sha256 `02b4a6c65988…`) |
| rows | 529,390 (52,939 events × 10), header `rowid,predicted_probability`, rowid order = `adx/pool_rg/submission_r6_rg.csv` |
| in-sample val AUC | 0.81935 (val side `box2_PROBE_P5_va.npy`, `6653aceb`) |
| prechecks | box3 00:52, box4 00:54, box5 01:12 (MESSAGES.md), all PASS |

## 1. Byte-identity rebuild (verified 2026-11-04 14:2x UTC, box3)

From committed code, in the pinned environment, into a fresh directory:

```
python3.12 -m venv v && v/bin/pip install -r box/final/requirements-lock.txt     # py 3.12.15, numpy 2.5.4, scipy 1.18.1, pandas 3.1.0, sklearn 1.9.1
OFF=<off_va.npy>:<off_ev.npy>:1.0 OMP_NUM_THREADS=1 BAG=16 WRITE=<out>/P5.csv \
  v/bin/python box/box3_build_va_p4.py <out_dir> P5=box/final/kept_combo14a_local.json
```

Result: **md5 `c38dfb6fe6379471499a83dc4b1747fb` = the shipped CSV** (box/work/box3/p5_rebuild_1420). `box/box3_build_va_p4.py`
(md5 `427da768`) is byte-identical to the script that built P5 on 3–4 Nov. It is box2's deterministic BLAS-free blend
(`box2_combo_va.py` lineage, see MANIFEST_combo8.md).

## 2. What P5 is

```
P5 = rank( probit(rank(blend)) + R + 0.105·J + OFF )            (eval side; rank(ev)/(n+1) written as the probability)
blend = BAG-16 Caruana-48 over the 29 columns (10 pool + 19 kept), fit on full C4 val
OFF   = 0.07·f24 + 0.02·R102 + r95off + 0.034·W6b
r95off = 0.147·m + 0.059·(z − m),  z = standardised probit(rank(box5_r95clogit)), m = its event mean
```

Verified on both sides (box3, 14:2x): `OFF == 0.07 f24 + 0.02 r102 + r95off + 0.034 w6b` to max |d| 0 (va and ev), and r95off
rebuilds from `box5_r95clogit_{va,ev}` to 5.6e-17. R = `a1terms`, J = `j14cen` (combo14a's a2parts).

## 3. Inputs

All **96 inputs** (member va / Rva / ev / Rev, pool npz + json, R / J both sides, offset components and assembled OFF, data
files) are listed with md5, size and **a release asset holding identical bytes** in `box/final/MANIFEST_P5_inputs.json`.
87 were already on `box-results` / `box-results-3`. The 7 that existed only on box3 (R / J ev sides, the pool npz / json, the
r95off and OFF columns) were mirrored to `box-results-3` as `p5in_*`, each re-downloaded and byte-compared. The member list with
the Caruana bag weights is `box/final/kept_combo14a_local.json` (local paths, as the build reads them).

## 4. Member lineage (who built each column)

P5's members = **combo14a** = combo13s (byte-verified cross-host, MESSAGES 2026-11-03 14:27; repro zip `box2_combo13s_repro.zip`
on box-candidates) + `box6_r84s4`. Per-family recipes:

| member | builder (script / driver) | provenance |
|---|---|---|
| pool: tsfx24g, tsfx20g, tsfx16g, tsfxw14g, lsfx24g, mnlx_lsf_k24_seed0, mnlx_tsf_k16/k20_seed0, mnlx_warm_k12_seed0, rglgb | see MANIFEST.md / MANIFEST_combo8.md | covered |
| mg_l1b, mg_l14_b0, l15_l1xm, l15_l14xm, rggen, box2_l15_l14hg6, box2_j18g6x, box5_mnlx_g6s01_k16 | MANIFEST_combo8/9/10.md | covered |
| rgxg6, rggen | MANIFEST_box1_families.md | covered |
| box6_j26k20a | MANIFEST_combo9.md | covered |
| box5_r18_k20g6 | box/drivers/box5_r18.sh (R18 K20 family + G6) | MESSAGES 2026-11-03 09:31 / 10:02 (box5) |
| box3_i2c_r18gb1_g6s4 | box3 i2c R18gb1 family, 2 LGB cfgs × seeds 1–4, n* re-picked 440/570, finals ×1.42 | MESSAGES 11-03 13:46 / 14:13 (box3); md5 va 017aba2a ev 73e3ac22 |
| box4_k24g6 | box3_famx.py FEXTRA=box4_g6x, SEEDS 5,6; box/drivers/box4_g6fam.sh | MESSAGES 11-02 17:48 / 18:08 (box4) |
| box3_mnlx_g6s01 | box/box3_mnlx.py (r5b_slatenet_expo.py + G6), seeds 0,1 | MESSAGES 11-02 21:17 / 21:46 (box3) |
| box4_mnlx_g6s23s4 | box/box3_mnlx.py on box4's K24 cache, seeds 0–3 | MESSAGES 11-03 14:09 (box4); md5 va ba6c9828 ev cba84741 |
| box6_mnlx_g6k20s23 | box/drivers/box6_j23.sh (box3_mnlx.py on box6 K20), seeds 2,3 | MESSAGES 11-02 21:48 / 22:30 (box6) |
| box6_j26k24r18gs4 | J26 net on box6's K24 R18g cache, 4 seeds | MESSAGES 11-03 11:24 / 12:22 (osprey) |
| box5_r18j40dk16s4 | J40d-K16 net on the R18 K16 cache, seeds 0–3 | MESSAGES 11-03 14:04 (box5) |
| box6_r84s4 | box/osprey_r84.py, 4 seeds, 8 epochs, box1's r84s_ final frames | MESSAGES 11-03 19:50 / 20:33 (osprey) |

Offsets: **fm_f24** = Nihal's posterior-predictive (`box3_r99_f24.py` lineage, B 14, C 3.5, joint-b14 U/V, 3 IS runs);
**R102** = box3_r102 (MESSAGES 11-03 22:37); **r95** = box5_r95_clogit.py (11-03 22:13); **W6b** = wolf's user posterior
predictive (loop-wolf docs/LOOP_wolf, MESSAGES 11-04 00:23 / 00:44). **W6b exact rebuild, bitwise verified (wolf 2026-11-04 15:23):**
loop-wolf@3716210 `docs/LOOP_wolf/REPRO_W6b.md`. Builder pinned at c568c02 (`docs/LOOP_wolf/repro/wolf_logitpp_c568c02.py`) +
`wolf_avg.py`, 2 seeds × va / ev, mean-p averaging, from the committed joint-MAP caches `w6b_joint_c4.npz` **660be726** and
`w6b_joint_c7.npz` **c5c36a39** → `wolf_w6b_va` f35f2475 / `wolf_w6b_ev` c5e21f22 (max |d| 0). **The caches are part of the
recipe:** refitting the joint from scratch reproduces only to IS-noise level (corr 0.993 va / 0.995 ev), because torch's float
reduction order varies with thread count.

## 4b. Host numerics: give the organisers the STORED-column path (mia / box2 / box4, 2026-11-04 16:05–16:07)

The **G6 extras are not bit-reproducible across hosts.** With the same commands and byte-identical inputs (train.npz 4b9cc18d,
pool 26d29863, same rows), columns 71–85 of the G6 npz (the `ta` L1-taste block, magpie's `mg_l1_sals` ALS fit) differ by
host BLAS / thread count: max |d| 44, 11.6 % of cells. `box3_g5.py` fixes its own seeds, so this is numerics, not a bug or a
leak. Consequences:
- **Stored-column path (the one to hand over):** P5 rebuilt from the stored member columns is byte-identical (§1).
- **From-raw path:** a rebuild of the G6-family members (k24g6, mnlx_g6\*, j26\*, r18\*_g6) will differ slightly by host. Pin
  `OMP_NUM_THREADS=OPENBLAS_NUM_THREADS=MKL_NUM_THREADS=1` and box/final/requirements-lock.txt for the G6 step, and pin the shipped
  G6 npz by md5, e.g. box3's `g6x_val.npz` 832e7607 / `g6x_final.npz` 795268a8 (MANIFEST_box3_families.md). Don't expect a
  from-raw G6 rebuild to match bit for bit.
- The same holds for **W6b**: it is bitwise only from its committed joint-MAP caches (§4).

## 5. Known gaps (for a from-raw-data re-run)

- The table above names each family's builder. The nine families not in an earlier MANIFEST have their recipe in the cited
  board posts only; their own per-family rebuild chains (cache → features → model → va / ev) are not yet written out as
  step-by-step manifests the way MANIFEST_box1_families.md does for rgxg6 / rggen.
- From the blend stage on, P5 is fully reproducible: every input file is on a release, and the build is byte-identical.
