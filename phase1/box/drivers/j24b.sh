#!/usr/bin/env bash
# box1 J24b (proposed to laptop 3 Nov): rgxg6l1 = rgx + G6 + L14 b0 columns in the rg LightGBM (7 seeds, val), gated vs
# pool + kept replacing rgxe (same base as J24's rgxg6 +0.00022). Writes box/work/j24b/RESULT.txt + posts.
R=/home/dcvetkovic/work/nesto/Huawei-TechArena-2026; J8=/home/dcvetkovic/work/nesto/jobs/j8; cd $R; W=box/work/j24b; mkdir -p $W; L=box/logs
F=$J8/data/rg/repo/data/feat; PY=$R/.venv/bin/python
$PY - <<'PY'
import glob, os, polars as pl
F='/home/dcvetkovic/work/nesto/jobs/j8/data/rg/repo/data/feat'
for g in sorted(glob.glob(f'{F}/rgxg6_*.parquet')):
    tail = os.path.basename(g)[len('rgxg6_'):]; l1 = f'{F}/rgl1_{tail}'; out = f'{F}/rgxg6l1_{tail}'
    if os.path.exists(out) or not os.path.exists(l1): print('skip', tail, os.path.exists(out)); continue
    a = pl.read_parquet(g); b = pl.read_parquet(l1); m = a.join(b, on='rowid', how='left')
    assert len(m) == len(a) and m[b.columns[1]].null_count() == 0, tail
    m.write_parquet(out); print('merged', tail, m.width - 1, 'cols')
PY
for s in 0 1 2 3 4 5 6; do ( cd $J8 && OMP_NUM_THREADS=10 .venv/bin/python -u r7_rg_lgbx.py --mode val --seeds $s --extra rgxg6l1 --pred-out $F/val_pred_rgxg6l1_s$s.parquet ) > $L/j24b_val_s$s.log 2>&1 & done; wait
grep -h 'val AUC' $L/j24b_val_s*.log
V=$(ls $F/val_pred_rgxg6l1_s*.parquet | paste -sd,)
( cd $J8 && .venv/bin/python - "$V" <<'PY'
import sys, numpy as np, polars as pl
P = np.load('pool_r6_rg.npz')
rid = pl.scan_csv('data/rg/repo/train.csv', schema_overrides={'rowid': pl.String}).select('rowid').collect(engine='streaming')['rowid'].to_numpy()
keys = rid[P['va_rowidx']].astype(str); rk = []
for f in sys.argv[1].split(','):
    p = pl.DataFrame({'rowid': keys}).join(pl.read_parquet(f, columns=['rowid', 'pred']), on='rowid', how='left')['pred'].to_numpy().astype(float)
    p = np.nan_to_num(p, nan=np.nanmean(p)); rk.append(pl.Series(p).rank().to_numpy() / len(p))
np.save('out_j8/va_rgxg6l1.npy', np.mean(rk, 0)); print('seeds', len(rk))
PY
)
cd /home/dcvetkovic/work/nesto/gtmp_j24 && $PY box/gate.py gate --name rgxg6l1_norgxe --val $J8/out_j8/va_rgxg6l1.npy --val-rows $J8/out_j8/pool_Rva.npy > $R/$W/gate_replace.txt 2>&1
cd $R; A=$(grep alone $W/gate_replace.txt); G=$(grep '^GATE' $W/gate_replace.txt)
echo "$A | $G" > $W/RESULT.txt
echo "- J24b rgxg6l1 (box1: rgx + G6 + L14 b0 in the rg LightGBM, 7 seeds, val): $A | replacing rgxe: $G (J24 rgxg6 on the same base: +0.00022)" >> box/RESULTS.md
echo "$(date -u '+%Y-%m-%d %H:%M') UTC | box1 → laptop, box2 | J24b rgxg6l1 val result: $A | replacing rgxe: $G (rgxg6 on the same base +0.00022). Submit side not built yet (say if wanted)." >> box/MESSAGES.md
git add box/RESULTS.md box/MESSAGES.md && git commit -q -m "box1 J24b result (auto)

Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>
Claude-Session: https://claude.ai/code/session_014qivek4QcZEzKzMMkeBY8M" && bash box/drivers/gitsync.sh; echo OK > $W/DONE
