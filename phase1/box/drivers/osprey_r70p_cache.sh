#!/usr/bin/env bash
# osprey R70p: K24 production VAL cache on twin v5 seed 6, fam2.sh's exact recipe (FT K24 + sphfit _lw for days 1-4, then
# pipeline.py val VAL_DAY=4), in box/work/tw5s6 (train/eval/meta = the twin's formatted files).
set -e
cd "$(dirname "$0")/../.."; . .venv/bin/activate
TW=$(cd ../box6_jobs/r6/work_c4/twin5f_s6 && pwd -P); W=box/work/tw5s6; K=24; mkdir -p $W
for f in train eval meta; do ln -sf $TW/$f.npz $W/$f.npz; done
FT="FT_LOGW=0.3 FT_EPOCHS=16"
BASE="PSKIP=1 BACKBONE=1 BB_COL=postU_pclick UCU=1 JOINT=1 POST_FIT=1 POST_ITEM=1 POST=1 RATES=1 NOCAL=1 OE=1 KAPPA=1 SPH=1 BAG=1 MF=1 FT=1 EV=1 CACHE_X=1 TARGETS=all SPHFIT=1 PIPE_SEED=3 $FT"
export DATA_DIR=$W OMP_NUM_THREADS=6 OPENBLAS_NUM_THREADS=6 MKL_NUM_THREADS=6
prep_day() { d=$1; c=$((1737331200 + d * 86400))
  ls $W/ft_c${c}_k${K}_*.npz >/dev/null 2>&1 || env K_SVD=$K $FT N_THREADS=6 python build_ft.py $d > $W/prep_ft_d$d.log 2>&1
  [ -f $W/sphfit_c${c}_k${K}_lw.npy ] || env VAL_DAY=$d K_SVD=$K $FT N_THREADS=6 python sphfit.py > $W/prep_sph_d$d.log 2>&1
  echo "  prep day$d done $(date +%T)"; }
for d in 1 2 3 4; do prep_day $d & done; wait
export OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8 MKL_NUM_THREADS=8
[ -f $W/VAL_CACHE_DONE ] || { python box/drivers/box6_peak.py env $BASE K_SVD=$K VAL_DAY=4 CACHE_PRE=v_ N_THREADS=16 python pipeline.py val > $W/val.log 2>&1; [ -f $W/v_Xva.npy ] && touch $W/VAL_CACHE_DONE; }
cmp -s $W/v_cols.txt box/work/k24/v_cols.txt && echo "cols == real K24 v_cols.txt" || echo "COLS DIFFER"
echo R70P_CACHE_DONE
