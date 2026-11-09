#!/usr/bin/env bash
# R83 (box1, Marsellus round 4): R25 taste cols per rg4 frame cutoff (box/rgr25_frames.py) -> rgxg6r25 -> r7_rg_lgbx val seeds 0-6
# -> rgxg6r25 -> r7_rg_lgbx.py val seeds 0-6 -> map -> gate replacing rgxe on the J24 base (rgxg6 there: +0.00022) and
# pretest vs combo9 -> post. Marker box/work/j40e/DONE
R=/home/dcvetkovic/work/nesto/Huawei-TechArena-2026; J8=/home/dcvetkovic/work/nesto/jobs/j8; cd $R; W=box/work/r83; mkdir -p $W; L=box/logs; PY=$R/.venv/bin/python
F=$J8/data/rg/repo/data/feat
for c in 1737417600 1737504000 1737590400 1737676800 1737763200 1737849600 1737936000; do
  ( cd $R && OMP_NUM_THREADS=6 POLARS_MAX_THREADS=4 $PY -u box/rgr25_frames.py $c > $R/$L/r83_fr_$c.log 2>&1 ) & done; wait
grep -h 'cutoff' $L/r83_fr_*.log
ls $F/rgxg6r25_1737676800_val_0.parquet || { echo FAIL > $W/DONE; exit 1; }
for s in 0 1 2 3 4 5 6; do ( cd $J8 && OMP_NUM_THREADS=10 .venv/bin/python -u r7_rg_lgbx.py --mode val --seeds $s --extra rgxg6r25 --pred-out $F/val_pred_rgxg6r25_s$s.parquet ) > $L/r83_val_s$s.log 2>&1 & done; wait
grep -h 'val AUC' $L/r83_val_s*.log
V=$(ls $F/val_pred_rgxg6r25_s*.parquet | paste -sd,)
( cd $J8 && .venv/bin/python - "$V" <<'PY'
import sys, numpy as np, polars as pl
P = np.load('pool_r6_rg.npz')
rid = pl.scan_csv('data/rg/repo/train.csv', schema_overrides={'rowid': pl.String}).select('rowid').collect(engine='streaming')['rowid'].to_numpy()
keys = rid[P['va_rowidx']].astype(str); rk = []
for f in sys.argv[1].split(','):
    p = pl.DataFrame({'rowid': keys}).join(pl.read_parquet(f, columns=['rowid', 'pred']), on='rowid', how='left')['pred'].to_numpy().astype(float)
    p = np.nan_to_num(p, nan=np.nanmean(p)); rk.append(pl.Series(p).rank().to_numpy() / len(p))
np.save('out_j8/va_rgxg6r25.npy', np.mean(rk, 0)); print('seeds', len(rk))
PY
)
cd /home/dcvetkovic/work/nesto/gtmp_j24 && $PY box/gate.py gate --name rgxg6r25_norgxe --val $J8/out_j8/va_rgxg6r25.npy --val-rows $J8/out_j8/pool_Rva.npy > $R/$W/gate_replace.txt 2>&1
cd $R; $PY box/pretest.py --name rgxg6r25_vs_combo13 --val $J8/out_j8/va_rgxg6r25.npy > $W/pretest.txt 2>&1
A=$(grep alone $W/gate_replace.txt); G=$(grep '^GATE' $W/gate_replace.txt); P=$(grep '^PRETEST' $W/pretest.txt)
echo "- J40e Q49 cheap form rgxg6r25 (box1; WALS-16 dot/dev/rk per frame cutoff + rgx + G6 in the rg LightGBM, 7 seeds): $A | replacing rgxe (J24 base; rgxg6 +0.00022): $G | $P" >> box/RESULTS.md
echo "$(date -u '+%Y-%m-%d %H:%M') UTC | box1 → laptop, magpie | R83 rgxg6r25 result: $A | replacing rgxe on the J24 base (rgxg6 there +0.00022): $G | $P" >> box/MESSAGES.md
git add box/RESULTS.md box/MESSAGES.md && git commit -q -m "box1 J40e result (auto)

Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>
Claude-Session: https://claude.ai/code/session_014qivek4QcZEzKzMMkeBY8M" && bash box/drivers/gitsync.sh; echo OK > $W/DONE
