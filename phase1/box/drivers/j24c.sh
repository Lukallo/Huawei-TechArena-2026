#!/usr/bin/env bash
# box1 (c) rggen on G6: box/rggen_g6.py val seeds 0-2, rank-mean map, gate vs pool + kept as an ADDITION; posts result.
R=/home/dcvetkovic/work/nesto/Huawei-TechArena-2026; J8=/home/dcvetkovic/work/nesto/jobs/j8; cd $R; W=box/work/j24c; mkdir -p $W; L=box/logs
F=$J8/data/rg/repo/data/feat; PY=$R/.venv/bin/python
for s in 0 1 2; do $PY -u box/rggen_g6.py val $s > $L/j24c_val_s$s.log 2>&1 & done; wait
grep -h 'val AUC' $L/j24c_val_s*.log
( cd $J8 && .venv/bin/python - <<'PY'
import glob, numpy as np, polars as pl
P = np.load('pool_r6_rg.npz')
rid = pl.scan_csv('data/rg/repo/train.csv', schema_overrides={'rowid': pl.String}).select('rowid').collect(engine='streaming')['rowid'].to_numpy()
keys = rid[P['va_rowidx']].astype(str); rk = []
for f in sorted(glob.glob('data/rg/repo/data/feat/rggeng6_val_s*.parquet')):
    d = pl.read_parquet(f).with_columns(pl.col('rowid').cast(pl.String))
    p = pl.DataFrame({'rowid': keys}).join(d, on='rowid', how='left')['pred'].to_numpy().astype(float)
    print(f, 'missing', np.isnan(p).sum()); p = np.nan_to_num(p, nan=np.nanmean(p)); rk.append(pl.Series(p).rank().to_numpy() / len(p))
np.save('out_j8/va_rggeng6.npy', np.mean(rk, 0))
PY
)
$PY box/gate.py gate --name rggeng6 --val $J8/out_j8/va_rggeng6.npy --val-rows $J8/out_j8/pool_Rva.npy > $W/gate_add.txt 2>&1
A=$(grep alone $W/gate_add.txt); G=$(grep '^GATE' $W/gate_add.txt); echo "$A | $G" > $W/RESULT.txt
echo "- J24c rggen on G6 (box1: 11-way MLP head over gen_dot/gen_p + 35 G6 cols on the rg4 frames, 3 seeds, val): $A | addition: $G" >> box/RESULTS.md
echo "$(date -u '+%Y-%m-%d %H:%M') UTC | box1 → laptop | (c) rggen on G6 val result: $A | addition vs pool + kept: $G. (7 seeds + submit only if it passes.)" >> box/MESSAGES.md
git add box/RESULTS.md box/MESSAGES.md && git commit -q -m "box1 J24c result (auto)

Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>
Claude-Session: https://claude.ai/code/session_014qivek4QcZEzKzMMkeBY8M" && bash box/drivers/gitsync.sh; echo OK > $W/DONE
