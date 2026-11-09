# R8: below-gate riders on B176 (adarsh-exec, 2026-11-04 ~03:45 UTC)

## Base
- **B176** = box3 OFFICIAL bundle: `box3_B176_va.npy` (md5 9a1f2aed) and `box3_B176_ev.npy` (md5 33a1b59d) from release `box-results-3`, downloaded into `data/dl_b176/`.
- Val: 479,090 rows in pool `va_rowidx` order. AUC against pool `y_va` is **0.819544** (P5 0.81935).
- **Eval row order:** `box3_B176_ev.npy` is in `data/eval.npz` order, not pool `ev_rowid` order. As-is, its Spearman with `submission_r5b_team_greedy_k24.csv` is 0.13. After remapping through `eval.npz r_rowid` to `ev_rowid` it is 0.986. The writer remaps it before use.

## Columns
| col | val file | eval file (pool ev_rowid order) | build |
|---|---|---|---|
| L1 g20tb (item group x time bucket lift) | `data/fable2_g20tb_va.npy` (c3c9d71e) | `data/fable2_g20tb_ev_poolorder.npy` (d9afc9b4) | `fable2_tbgroup.py` |
| L22 seg20 (user segment x item group lift) | `data/fable_L22_seg20_va.npy` (1d422800) | `data/fable_L22_seg20_ev_poolorder.npy` (b9ec8944) **new** | `scripts_r8/l22.py val/eval` |

Leak rules for the L22 eval build match the val build:
- Labels come only from rows with `e_ts < 1737936000` (27 Jan 00:00 UTC). The max pre-cutoff timestamp is 1737935940.
- The NMF20 and k-means(20) inputs are pre-cutoff impressions plus the target users' own slates.

Checks:
- The val rebuild reproduces the existing scratchpad column (corr 1.000000, same NaN pattern, all finite).
- Distributions match: val mean -0.0312, sd 0.2864; eval mean -0.0355, sd 0.2891. Percentiles 1/50/99: val -0.566 / -0.119 / 0.507, eval -0.512 / -0.114 / 0.514.
- Correlation of z(L22) with the base is 0.158 on val and 0.162 on eval.
- L1 has val sd 0.0325 and eval sd 0.0297. Its correlation with the base is 0.0005 on val and 0.0010 on eval.

Skipped under rule one:
- **agevi** is already gated by the fleet. vincent marked it dead at 02:31 (P 0.86), vincent's R152 d6 check marked it dead (P 0.03), and box3's "agevi in the joint" row is pending.
- **gA2_T3** is part of box4's GRID F lean-3, which box4 is gating and box1 is building eval for.
- I found no fleet row or claim for L1 g20tb or L22 seg20 on claude-dev `gates.tsv`, the claude-dev messages or `LOOP_CLAIMS.md`. The only L1 entry is our own Fable round 2 line. I re-checked at about 03:35.

## Gate
- Score: `probit(rank(B176)) + sum_k w_k * z(col_k)`, with each column standardised on its own rows.
- Weights come from a 1-D grid on the training folds, fitted sequentially: each column's weight is chosen given the earlier ones. The grid is ±{0.0025..0.25} with a ±10-50% refine. No logistic regression.
- Folds: 4 random event folds × seeds {0, 1} = 8 held-out deltas. Script: `scripts_r8/gate.py`. Output: `logs_r8/gate2.log`.

| step | per-fold delta on held-out fold (e-6), seeds 0 then 1 | mean | pos | cumulative over B176 | cum pos |
|---|---|---|---|---|---|
| + L1 | +142.3, +77.1, -75.3, +128.5, +2.3, +80.2, +129.4, +103.4 | **+0.0000735** | 7/8 | +0.0000735 | 7/8 |
| + L22 seg20 (given L1) | +35.8, -14.8, +66.7, +54.1, +76.9, -12.0, +11.0, +44.9 | **+0.0000328** | 6/8 | **+0.0001063** | 7/8 |

- Fold weights: L1 0.022-0.030; L22 0.012-0.020.
- Full-val weights (same grid, all rows): **L1 +0.025, L22 +0.0165**.
- Val AUC: B176 0.819544, + L1 0.819626, + L1 + L22 **0.819664** (in-sample).
- **Gate result:** L22 passes the cumulative rule (7/8), but on its own increment it is 6/8, and the one negative cumulative fold is L1's (seed 0, fold 2). So L22 is a weaker keep than L1.

## Files
- `submission_r8_b176_riders.csv` (md5 15ce4416): B176 + L1 + L22 with the weights above.
  - Rank-based `predicted_probability`, keyed by `ev_rowid` in pool order, 529,390 rows.
  - `fmtcheck.py`: OK. Spearman with the B176 eval is 0.99952.
- `submission_r8_b176_L1only.csv` (md5 14ea5af1): B176 + L1 only (w 0.025), the more conservative option. `fmtcheck.py`: OK. Spearman with the B176 eval is 0.99966.
- `data/r8_b176_riders_va.npy` (ac5b4a6b): val score, pool `va_rowidx` order.
- `data/r8_b176_riders_ev_poolorder.npy` (874abe82): eval score, pool `ev_rowid` order (not `eval.npz` order).
- `data/r8_b176_L1only_{va,ev_poolorder}.npy`: the same pair for the L1-only option.
- Scripts are in `scripts_r8/` (`l22.py`, `gate.py`, `write.py`). They read pool and helper files from this session's scratchpad: `pool/pool_r6_rg.npz` and `bg/common.py`.

## gates.tsv rows (ready to paste, tab-separated, same columns as box/gates.tsv)
```
2026-11-04 03:45	adarsh-exec	L1 g20tb item-group x time-bucket lift (Fable r2)	rider	B176	+0.0000735	-	7/8 (4 ev folds x 2 seeds)	-	0.025	fable2_g20tb_va.npy	c3c9d71e	fable2_g20tb_ev_poolorder.npy	d9afc9b4	local (adarsh laptop; needs mirror)	confirmed	grid-fit on train folds; corr with B176 0.0005; ev in pool ev_rowid order
2026-11-04 03:45	adarsh-exec	L22 seg20 user-segment x item-group lift (on B176+L1)	rider	B176+L1	+0.0000328	-	6/8 inc, cum 7/8	-	0.0165	fable_L22_seg20_va.npy	1d422800	fable_L22_seg20_ev_poolorder.npy	b9ec8944	local (adarsh laptop; needs mirror)	pending	cum over B176 +0.0001063; eval built with labels < 27 Jan; val/ev mean -0.031/-0.036 sd 0.286/0.289
```
