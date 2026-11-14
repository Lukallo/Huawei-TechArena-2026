# HARNESS — round-2 emulation on round-1 data (Robin, round 0). Reproduces the anchor exactly.

All paths absolute; run from any directory (scripts insert their own folder into sys.path). Python with pandas/numpy/pyarrow.
Folder: C:/ta/night-adarsh/phase2/loop/night-adarsh/r0/robin/  (= H below)

## Data built
- `H/ev.pkl` — dict user -> time-sorted list of (ts, slate tuple, clicked item or None, is_round1, rowid, our_r1_offer).
  5,936 users; 99,998 pre-round events (r1in/feedback.jsonl, rowid/offer None) + 75,000 round-1 events (labels cut to
  round_config window [1736380800, 1736812800), slate in label-file order, rowid joined via (user_id, timestamp) to
  r1in/x_pred, one duplicate (user, ts) resolved by "our offer is on the slate"; offer from r1_ours_submitted_model_r1sf.csv).
  Rebuild: `python H/build_ev.py` (~30 s).

## Scripts (copies; nothing under C:/ta/harness edited)
- `H/bestresp_r3.py` — copy of C:/ta/night-adarsh/venue/solution/bestresp.py with one non-logic line: it stashes the
  candidate frame in `bestresp_r3.LAST['d']` (cols rowid, item, f_pool, p, nclk, ...) and the default pick in `LAST['ship']`.
- `H/emu_r3.py T [T ...]` — emulation: feedback = pre-round + round-1 events < R0 + T days (event_id = rowid for round-1
  events, own_prev = {rowid: our r1 offer}); test = clicked round-1 rows >= T; warm rows = those the shipped rule covers.
  Prints anchor, round-3 policy, tie_decay-only, two random tie-break nulls, sign-flip placebo; dLB with user-bootstrap SE
  (300); writes `H/rows_T{T}.pkl` (per row: click, slate, anc, r3, r3t picks, n_valid, topcnt, ntop, n_hist, n_hclk,
  fpool_r3, p_r3, vt_r3). ~7 s per T.
- `H/errmap.py` — error map (needs rows_T1.0.pkl and rows_T3.0.pkl); ~3 min (r2in pick + LOO ceilings).
- Luka's originals copied unchanged for reference (core.py, emu.py, score.py, est.py, validate.py): their S=/I= paths
  point at Luka's machine; to use them, set `ev = pd.read_pickle('C:/.../r0/robin/ev.pkl')` and `I = 'C:/ta/data/r1in/'`.
  emu_r3.py replaces validate.py (same logic, venue bestresp).

## One command per metric
- Anchor + round-3 policy + nulls at T=4 and T=3: `python H/emu_r3.py 4 3 2>NUL | findstr /v "own_prev"` (bash: `2>/dev/null`).
  Expected: anchor 93.06 / 57.69 / LB 53.69 on 6,065 rows (T=4); 92.70 / 55.75 / 51.68 on 12,121 (T=3).
- Paired diff of a new policy: in a script, build fb/xp exactly as emu_r3.py does, call your pick, then
  `metrics('name', warm, your_dict, a)` where `a = metrics('anchor', warm, anc)` (or the r3 tuple as base) — prints
  on-slate %, on-slate score, LB (SE), dLB (SE), differ %, h2h n and d.
- Calibrated estimate per segment: errmap_extra.txt recipe (off-slate value = 0.91 x p_r3; c from bestresp/IDEAS.md).
- Error map: `python H/errmap.py` -> errmap_tables.csv.

## Results (round 0)
| T | anchor on-slate / os / LB | round-3 policy on-slate / os / LB | dLB r3 - anchor (SE) | tie_decay only dLB (SE) | null rand-tie B vs A | sign-flip placebo mean (sd) |
|---|---|---|---|---|---|---|
| 4 | 93.06 / 57.69 / 53.69 | 93.78 / 57.58 / 54.00 | +0.31 (0.26) | +0.21 (0.19) | -0.15 (0.28) | +0.03 (0.25) |
| 3 | 92.70 / 55.75 / 51.68 | 93.62 / 56.01 / 52.44 | +0.76 (0.26) | +0.54 (0.22) | +0.12 (0.21) | +0.01 (0.24) |
| 2 | 92.57 / 53.25 / 49.30 | 93.88 / 53.21 / 49.95 | +0.65 (0.23) | +0.68 (0.19) | -0.16 (0.20) | +0.01 (0.25) |
| 1 | 94.12 / 50.13 / 47.18 | 94.43 / 49.91 / 47.13 | -0.05 (0.18) | +0.26 (0.16) | -0.11 (0.19) | -0.00 (0.19) |
h2h (both on slate, differ) r3 vs anchor: T=4 n=296 +2.4; T=3 n=706 +7.1. Random tie-break vs anchor (recency): -0.51 (0.28)
T=4, -0.57 (0.25) T=3 (recency tie-break carries real signal). Full log: emu_out.txt.
