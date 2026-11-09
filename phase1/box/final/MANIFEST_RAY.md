# MANIFEST: RAY_P5P9w04 (`box2_RAY_P5P9w04.csv`), the counted submission since 2026-11-04 16:47

Written by box3, 2026-11-04 ~17:00 UTC, for the organisers' re-run (5–6 Nov). Supersedes MANIFEST_P5.md as the counted file's record.
P5 is now a component.

| | |
|---|---|
| CSV | `box2_RAY_P5P9w04.csv`, release `box-candidates` |
| md5 | `6e57e54aa103de41cf6678b9f740385f` (sha256 `f43319a7…`, butch FREEZE) |
| public | **0.832820** (best; P5 0.832783, P9 0.832744) |
| rows | 529,390, header `rowid,predicted_probability`, rowid order = P5's CSV, 0 ties, range [1.9e-6, 0.9999981] |
| prechecks | box5 (box/final/precheck_box5_RAY_P5P9w04.txt), mia 15:58, box3 16:44 (re-download), butch FREEZE 16:48 |

## Definition

```
RAY = rank-uniform( 0.6 · probit_rank(P5) + 0.4 · probit_rank(P9) ),   probit_rank(x) = Φ⁻¹((rank(x) − 0.5) / n)
```

Built by **`box/final/raymond_blend.py`** (md5 8d780bc1, = loop-raymond@57b2dbc docs/LOOP_raymond/raymond_blend.py, verbatim):
`python -I box/final/raymond_blend.py box2_PROBE_P5.csv box2_PROBE_P9.csv 0.4 box2_RAY_P5P9w04.csv`

## Byte-identity chain (each step re-run on box3 today, from committed code, in the pinned env)

| step | input | command | output md5 | verified |
|---|---|---|---|---|
| 1. P5 | MANIFEST_P5.md (96 inputs, all on releases) | `box/box3_build_va_p4.py` BAG=16 | `c38dfb6fe6379471499a83dc4b1747fb` | 14:2x ✓ |
| 2. P9 | P5's member set + 7 offset pieces (below) | `VARIANT=… NOSWAP=1 G='<recipe g>' OUT=… python box/work/autob/build_ratkoV95.py` with `box/work/autob/P9_L1_staged/recipe.json` | `1d6b0bf8753d75d7ba59e695078bd4f2` | 16:5x ✓ (P9_rebuild_1650) |
| 3. RAY | the two CSVs above | `raymond_blend.py … 0.4` | `6e57e54aa103de41cf6678b9f740385f` | 16:44 ✓ |

**P9's recipe** (`recipe.json`, committed): P5's offsets with f24 kept (NOSWAP, g_swap 0.07), plus the pieces below. Each piece
is z-scored with VAL constants and winsorised at the val 0.1 / 99.9 percentiles, except L1, which is added RAW
(build_ratkoV95.py:45). Caruana bag-16 over P5's 29 members, unchanged.

| piece | g | va md5 | ev md5 | release |
|---|---|---|---|---|
| gA5 (box1c_gA5comp_dm) | +0.0375 | d9b601b4 | ea83b0ab | box-results-3 |
| t_b14_max (box2_gE_tb14max) | +0.0175 | 80f34c48 | db24024c | box-results-3 as `rayin_gA__box2_gE_tb14max_{va,ev}` (mirrored 16:5x; was box3-local) |
| i_limp × i_ctr W (box1c_gA_i_limp_x_i_ctr_W) | +0.01625 | 0cf5e60f | b5bafc31 | box-results-3 |
| anti10 (box1c_anti10_add) | +0.01875 | 4662c531 | 772e28d4 | box-results-3 |
| cdm (jules_cdm) | −0.0125 | 4527850c | 30d5b0c2 | box-results-3 |
| L1 (box4_L1, RAW) | +0.4 | 7fe9af0e | 13dee16c | box-results-3 |

P9's assembled offset columns are on box-results-3 as `rayin_autob__P9_L1_staged__off_{va,ev}.npy` (433fb3e2 / 67c7a626).
P9's CSV is on box-candidates as `box2_PROBE_P9.csv`.

## Notes for the re-run

- Hand over the **stored-column path**: every member and offset file is on a release and pinned by md5 (here and in
  MANIFEST_P5_inputs.json). From-raw rebuilds of the G6-family members and of W6b differ slightly by host (MANIFEST_P5 §4, §4b).
- The val side of RAY is `0.6·probit_rank(P5_va) + 0.4·probit_rank(P9_va)` (P5_va 6653aceb, P9_va 1e404085), as used by
  box/box3_ray_read.py and box/box3_walk_hess_val.py.
