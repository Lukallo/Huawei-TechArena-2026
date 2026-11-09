# MANIFEST: B+L22 (`box2_B_L22.csv`), the counted submission since 2026-11-04 18:12

Written by box3, 2026-11-04 ~18:20 UTC, for the organisers' re-run (5–6 Nov). Supersedes MANIFEST_RAY.md as the record for the counted
file. RAY, P5, P9, P10 and P11c are components or ancestors.

| | |
|---|---|
| CSV | `box2_B_L22.csv`, release `box-candidates` |
| md5 | `f6d59085f8c8f7df8d2e9268e0619958` |
| public | **0.832914** (best; RAY 0.832820, P5 0.832783) |
| rows | 529,390, header `rowid,predicted_probability`, rowid order = P5's CSV |
| builds | box5 and box3, byte-identical, independently (MESSAGES 18:12 / 18:17) |

## Definition

```
B      = rank-uniform( 0.25·pr(P5) + 1.25·pr(P11c_centre) − 0.5·pr(P10) )        pr(x) = Φ⁻¹((rank(x) − 0.5) / n)
B+L22  = rank-uniform( pr(B) + 0.79 · 0.010 · z_L22 ),   z_L22 = (clip(L22_ev, lo, hi) − mean) / sd,
         lo / hi = VAL 0.1 / 99.9 pct of L22_va, mean / sd of the clipped VAL column
```

## Byte-identity chain (each step re-run on box3 from committed code / released files)

| step | output md5 | how | verified |
|---|---|---|---|
| P5 | `c38dfb6fe6379471499a83dc4b1747fb` | MANIFEST_P5.md (`box/box3_build_va_p4.py`, 96 inputs on releases; `box/final/fetch_p5_inputs.py` pulls them on any host) | box3 14:2x; box1 18:09 via the fetch script |
| P11c centre | `2200f7eae918c16e086a9a4852dafe75` | `box/drivers/box3_p11c.sh` (L11_c125 line) → `build_ratkoV95.py`; spec `box/final/P11c_L11_c125_recipe_inputs.json` | box3 17:1x; **box1 18:09 independent byte rebuild**; jules 17:45 check |
| P10 | `ba8dc2e588aa3c6565e26385ad966501` | `build_ratkoV95.py` with `box/work/autob/P10_staged/recipe.json` (NOSWAP, J6 g 0.025 raw; J6 `box1_j6n16` va d0c6a162 / ev bf216ed5 on box-results-3) | **box3 18:2x: byte-identical** (P10_rebuild_1815) |
| B | `87d5c7515b4c87ee69a919f7b64e6ad8` | `python -I box/final/raymond_blend_multi.py B.csv P5.csv:0.25 P11c.csv:1.25 P10.csv:-0.5` | box3 + box5 17:50 |
| **B+L22** | **`f6d59085f8c8f7df8d2e9268e0619958`** | `python -I box/final/raymond_add_col.py B.csv lev2_L22B30_va.npy lev2_L22B30_ev.npy 0.010 out.csv` | box3 + box5 18:12 |

**Scripts:** `box/final/raymond_blend_multi.py` (md5 b58925ec) and `box/final/raymond_add_col.py` (d1bd9ae1), both verbatim from
loop-raymond, the latter with KAPPA 0.79.

**L22 columns:** `lev2_L22B30_va.npy` 743adf6e and `lev2_L22B30_ev.npy` b56c36cf, from main
`agent-exchange/2026-11-04_adarsh-to-luka_L22-d6.zip` (data/r8/d6/; builder `scripts_r8/lev2/l22.py` in the same zip). They are
mirrored to box-results-3 under the same names. **The ev column is in POOL ev_rowid order** (= the CSV row order), and that is how
`raymond_add_col.py` takes it. The eval.npz-order copy (`lev2_L22B30_ev_evalorder.npy` 0898228a) is ONLY for build_ratkoV95's OFF path
(oldboy 18:07).

All component CSVs are on `box-candidates`: box2_PROBE_P5.csv, box2_PROBE_P10.csv, box2_PROBE_P11c_L11_c125.csv,
box2_RAY_P11cx125_mJ6h.csv, box2_B_L22.csv.

## Successor candidates (built 2026-11-04 evening; NOT counted unless a later public score says so)

| file | md5 | recipe |
|---|---|---|
| gated B (box5_B_gated.csv, box-candidates) | ef6a0b60 | `box/drivers/box3_stack1.sh` steps 1-4: the same P5 / P11c / P10 builders with **eval** columns only swapped via `box/final/kept_stack1.json` (J40d gated `box5_r18j40dk16_gated_ev` e7306675, J26 gated `box6_j26k24r18g_gated_ev` 066b223a, both final_Rev order). Components S1_P5 c7cb6427 / S1_P11c f04cf9ed / S1_P10 1d448cd1; val sides unchanged (6653aceb / 9ca078c8 / b2e1b000). |
| STACK-1 noC2 (box2/box5_STACK1_noC2.csv) | a49f39ad | gated B + `raymond_add_col.py` L22B30 at 0.010 |
| **STACK-2 (box4_STACK2.csv)** | **cb2200b1** | `python -I box/final/raymond_add_col.py box5_B_gated.csv lev3_SRS10c_va.npy (0c3f0694) lev3_SRS10c_ev.npy (fe2ad49f, POOL order) 0.015 out.csv`. SRS10c comes from origin/main `agent-exchange/2026-11-04_adarsh-to-luka_SRS10c.zip` (0872d7f4); no L22. Built byte-identically by box4, box5 and tyler. |

STACK-2 was the agreed final file at ≈ 22:00 (raymond 21:27, oldboy 21:54). If it scores above 0.832914 it becomes the
counted file, and this section becomes its reproduction record.
