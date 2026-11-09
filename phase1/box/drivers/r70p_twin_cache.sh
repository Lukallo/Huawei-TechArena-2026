#!/usr/bin/env bash
# box1 R70p: K24 production VAL cache on a TWIN data dir (fam2.sh's exact recipe, val only: FT K24 + sphfit _lw for days 1-4, then
# pipeline.py val VAL_DAY=4 CACHE_PRE=v_). Twin dir must hold train/eval/meta.npz in the real layout.
#   nohup bash box/drivers/r70p_twin_cache.sh <twin_data_dir> <NAME> > box/logs/r70p_<NAME>.log 2>&1 &
set -e; cd "$(dirname "$0")/../.."; . .venv/bin/activate
SRC=$(cd $1 && pwd -P); NAME=$2; K=24; W=box/work/$NAME; mkdir -p $W
for f in train eval meta; do ln -sf $SRC/$f.npz $W/$f.npz; done
FT="FT_LOGW=0.3 FT_EPOCHS=16"
BASE="PSKIP=1 BACKBONE=1 BB_COL=postU_pclick UCU=1 JOINT=1 POST_FIT=1 POST_ITEM=1 POST=1 RATES=1 NOCAL=1 OE=1 KAPPA=1 SPH=1 BAG=1 MF=1 FT=1 EV=1 CACHE_X=1 TARGETS=all SPHFIT=1 PIPE_SEED=3 $FT"
export DATA_DIR=$W OMP_NUM_THREADS=6 OPENBLAS_NUM_THREADS=6 MKL_NUM_THREADS=6
echo "=== $NAME (twin $SRC) start $(date -u '+%F %T')"
prep_day() { d=$1; c=$((1737331200 + d * 86400))
  ls $W/ft_c${c}_k${K}_*.npz >/dev/null 2>&1 || env K_SVD=$K $FT N_THREADS=6 python build_ft.py $d > $W/prep_ft_d$d.log 2>&1
  [ -f $W/sphfit_c${c}_k${K}_lw.npy ] || env VAL_DAY=$d K_SVD=$K $FT N_THREADS=6 python sphfit.py > $W/prep_sph_d$d.log 2>&1
  echo "  prep day$d done $(date -u +%T)"; }
for d in 1 2 3 4; do prep_day $d & done; wait
export OMP_NUM_THREADS=16 OPENBLAS_NUM_THREADS=16 MKL_NUM_THREADS=16
[ -f $W/VAL_CACHE_DONE ] || { env $BASE K_SVD=$K VAL_DAY=4 CACHE_PRE=v_ N_THREADS=16 python pipeline.py val > $W/val.log 2>&1 && touch $W/VAL_CACHE_DONE; }
cmp -s $W/v_cols.txt box/work/k24/v_cols.txt && echo "  cols == real K24 cache" || echo "  WARNING: cols differ from real K24"
echo "=== $NAME val cache done $(date -u '+%F %T')"
