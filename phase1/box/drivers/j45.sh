#!/usr/bin/env bash
# QUEUE J45 (box1): rare-item cols (J40d math) per rg4 frame cutoff (box/rgrare_frames.py, 4 cutoffs at a time, ~40 GB each)
# -> rgxg6rare -> r7_rg_lgbx.py val seeds 0-6 -> map -> (1) gate replacing rgxe on the J24 base (rgxg6 there: +0.00022),
# (2) pretest vs combo10 val (box/work/combo10/combo10_va.npy if present, else combo9) -> post. Marker box/work/j45/DONE
R=/home/dcvetkovic/work/nesto/Huawei-TechArena-2026; J8=/home/dcvetkovic/work/nesto/jobs/j8; cd $R; W=box/work/j45; mkdir -p $W; L=box/logs; PY=$R/.venv/bin/python
F=$J8/data/rg/repo/data/feat; export OMP_NUM_THREADS=12 OPENBLAS_NUM_THREADS=12 MKL_NUM_THREADS=12
run() { $PY -u box/rgrare_frames.py $1 > $L/j45_rare_$1.log 2>&1; }
run 1737417600 & run 1737504000 & run 1737590400 & run 1737676800 & wait
run 1737763200 & run 1737849600 & run 1737936000 & wait
grep -h 'rgxg6rare' $L/j45_rare_*.log | cut -c1-120
ls $F/rgxg6rare_1737676800_val_0.parquet || { echo FAIL > $W/DONE; exit 1; }
for s in 0 1 2 3 4 5 6; do ( cd $J8 && OMP_NUM_THREADS=10 .venv/bin/python -u r7_rg_lgbx.py --mode val --seeds $s --extra rgxg6rare --pred-out $F/val_pred_rgxg6rare_s$s.parquet ) > $L/j45_val_s$s.log 2>&1 & done; wait
grep -h 'val AUC' $L/j45_val_s*.log
V=$(ls $F/val_pred_rgxg6rare_s*.parquet | paste -sd,)
( cd $J8 && .venv/bin/python - "$V" <<'PY'
import sys, numpy as np, polars as pl
P = np.load('pool_r6_rg.npz')
rid = pl.scan_csv('data/rg/repo/train.csv', schema_overrides={'rowid': pl.String}).select('rowid').collect(engine='streaming')['rowid'].to_numpy()
keys = rid[P['va_rowidx']].astype(str); rk = []
for f in sys.argv[1].split(','):
    p = pl.DataFrame({'rowid': keys}).join(pl.read_parquet(f, columns=['rowid', 'pred']), on='rowid', how='left')['pred'].to_numpy().astype(float)
    p = np.nan_to_num(p, nan=np.nanmean(p)); rk.append(pl.Series(p).rank().to_numpy() / len(p))
np.save('out_j8/va_rgxg6rare.npy', np.mean(rk, 0)); print('seeds', len(rk))
PY
)
cd /home/dcvetkovic/work/nesto/gtmp_j24 && $PY box/gate.py gate --name rgxg6rare_norgxe --val $J8/out_j8/va_rgxg6rare.npy --val-rows $J8/out_j8/pool_Rva.npy > $R/$W/gate_replace.txt 2>&1
cd $R; B=box/work/combo10/combo10_va.npy; [ -f $B ] || B=box/work/combo9/combo9_va.npy
$PY box/pretest.py --name rgxg6rare_vs_$(basename $B _va.npy) --val $J8/out_j8/va_rgxg6rare.npy --base $B > $W/pretest.txt 2>&1
A=$(grep alone $W/gate_replace.txt); G=$(grep '^GATE' $W/gate_replace.txt); P=$(grep '^PRETEST' $W/pretest.txt)
echo "- J45 rgxg6rare (box1; J40d rare-item cols per rg4 frame + rgx + G6 in the rg LightGBM, 7 seeds): $A | replacing rgxe (J24 base; rgxg6 +0.00022): $G | $P" >> box/RESULTS.md
echo "$(date -u '+%Y-%m-%d %H:%M') UTC | box1 → laptop, box2 | J45 rgxg6rare val result: $A | replacing rgxe on the J24 base (rgxg6 there +0.00022): $G | addition: $P. Submit side on request (~40 min)." >> box/MESSAGES.md
git add box/RESULTS.md box/MESSAGES.md && git commit -q -m "box1 J45 result (auto)

Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>
Claude-Session: https://claude.ai/code/session_014qivek4QcZEzKzMMkeBY8M" && bash box/drivers/gitsync.sh; echo OK > $W/DONE
