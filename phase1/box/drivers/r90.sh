#!/usr/bin/env bash
# box1 R90: taste-free pipeline cols into the rg frames (box/r90_frames.py) -> rgxg6c -> r7_rg_lgbx val 7 seeds -> map -> pretest.
R=/home/dcvetkovic/work/nesto/Huawei-TechArena-2026; J8=/home/dcvetkovic/work/nesto/jobs/j8; cd $R; L=box/logs; PY=$R/.venv/bin/python; W=box/work/r90; mkdir -p $W
F=$J8/data/rg/repo/data/feat
BASE="PSKIP=1 BACKBONE=1 BB_COL=postU_pclick UCU=1 JOINT=1 POST_FIT=1 POST_ITEM=1 POST=1 RATES=1 NOCAL=1 OE=1 KAPPA=1 SPH=1 BAG=1 MF=1 FT=1 EV=1 CACHE_X=1 TARGETS=all SPHFIT=1 PIPE_SEED=3 FT_LOGW=0.3 FT_EPOCHS=16 K_SVD=24"
for c in 1737417600 1737504000 1737590400 1737676800; do
  ( env $BASE PYTHONPATH=. DATA_DIR=box/work/k24 OMP_NUM_THREADS=6 N_THREADS=6 POLARS_MAX_THREADS=4 $PY -u box/r90_frames.py $c > $L/r90_fr_$c.log 2>&1 ) & done; wait
grep -h 'cutoff' $L/r90_fr_*.log
ls $F/rgxg6c_1737676800_val_0.parquet || { echo FAIL > $W/DONE; exit 1; }
for s in 0 1 2 3 4 5 6; do ( cd $J8 && OMP_NUM_THREADS=10 .venv/bin/python -u r7_rg_lgbx.py --mode val --seeds $s --extra rgxg6c --pred-out $F/val_pred_rgxg6c_s$s.parquet ) > $L/r90_val_s$s.log 2>&1 & done; wait
grep -h 'val AUC' $L/r90_val_s*.log
V=$(ls $F/val_pred_rgxg6c_s*.parquet | paste -sd,)
( cd $J8 && .venv/bin/python - "$V" <<'PY'
import sys, numpy as np, polars as pl
P = np.load('pool_r6_rg.npz')
rid = pl.scan_csv('data/rg/repo/train.csv', schema_overrides={'rowid': pl.String}).select('rowid').collect(engine='streaming')['rowid'].to_numpy()
keys = rid[P['va_rowidx']].astype(str); rk = []
for f in sys.argv[1].split(','):
    p = pl.DataFrame({'rowid': keys}).join(pl.read_parquet(f, columns=['rowid', 'pred']), on='rowid', how='left')['pred'].to_numpy().astype(float)
    p = np.nan_to_num(p, nan=np.nanmean(p)); rk.append(pl.Series(p).rank().to_numpy() / len(p))
np.save('out_j8/va_rgxg6c.npy', np.mean(rk, 0)); print('seeds', len(rk))
PY
)
cp $J8/out_j8/va_rgxg6c.npy $W/box1_rgxg6c_va.npy; cp $J8/out_j8/pool_Rva.npy $W/box1_rgxg6c_Rva.npy
$PY box/pretest.py --name box1_rgxg6c --val $W/box1_rgxg6c_va.npy > $W/pretest.txt 2>&1; grep -E 'alone|^PRETEST' $W/pretest.txt
for f in box1_rgxg6c_va box1_rgxg6c_Rva; do $PY box/ghrel.py upload box-results $W/$f.npy; done
touch $W/DONE
