#!/usr/bin/env bash
# Build one sf-recipe lineage in its own DATA_DIR (box/work/<NAME>): ft + sphfit at days 1..7 (parallel per day),
# VAL_DAY=4 pipeline cache (prefix v_), final cache (final_*). Resumable: every step skips outputs that exist.
#   nohup bash box/drivers/fam.sh NAME K "EXTRA ENV" > box/logs/fam_NAME.log 2>&1 &
# Done markers: box/work/NAME/VAL_CACHE_DONE, box/work/NAME/FINAL_CACHE_DONE, box/work/NAME/FAM_DONE
set -e
cd "$(dirname "$0")/../.."
NAME=$1; K=$2; EXTRA=${3:-}
W=box/work/$NAME; mkdir -p $W
for f in train eval meta; do [ -e $W/$f.npz ] || ln -s ../../../data/$f.npz $W/$f.npz; done
. .venv/bin/activate
FT="FT_LOGW=0.3 FT_EPOCHS=16"
BASE="PSKIP=1 BACKBONE=1 BB_COL=postU_pclick UCU=1 JOINT=1 POST_FIT=1 POST_ITEM=1 POST=1 RATES=1 NOCAL=1 OE=1 KAPPA=1 SPH=1 BAG=1 MF=1 FT=1 EV=1 CACHE_X=1 TARGETS=all SPHFIT=1 PIPE_SEED=3 $FT"
export DATA_DIR=$W
echo "=== $NAME K$K [$EXTRA] start $(date '+%F %T')"
prep_day() {
  export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4
  d=$1; c=$((1737331200 + d * 86400))
  ls $W/ft_c${c}_k${K}_*lw0.3.npz >/dev/null 2>&1 || env K_SVD=$K $FT $EXTRA N_THREADS=4 python build_ft.py $d > $W/prep_ft_d$d.log 2>&1
  [ -f $W/sphfit_c${c}_k${K}_lw.npy ] || env VAL_DAY=$d K_SVD=$K $FT $EXTRA N_THREADS=4 python sphfit.py > $W/prep_sph_d$d.log 2>&1
  echo "  prep day$d done $(date +%T) $(grep -h 'best dev' $W/prep_sph_d$d.log 2>/dev/null | tail -1)"
}
pids=""; for d in 1 2 3 4 5 6 7; do prep_day $d & pids="$pids $!"; done
for p in $pids; do wait $p; done
export OMP_NUM_THREADS=16 OPENBLAS_NUM_THREADS=16 MKL_NUM_THREADS=16
if [ ! -f $W/VAL_CACHE_DONE ]; then
  /usr/bin/time -v env $BASE $EXTRA K_SVD=$K VAL_DAY=4 CACHE_PRE=v_ N_THREADS=16 python pipeline.py val > $W/val.log 2>&1
  grep -E "VAL (LightGBM|bag)|Maximum resident" $W/val.log || true
  touch $W/VAL_CACHE_DONE
fi
echo "  val cache done $(date +%T)"
if [ ! -f $W/FINAL_CACHE_DONE ]; then
  mkdir -p $W/l1
  /usr/bin/time -v env $BASE $EXTRA K_SVD=$K N_THREADS=16 PRED_OUT=$W/l1/sf_ev.npy python pipeline.py final > $W/final.log 2>&1
  grep -E "Maximum resident" $W/final.log || true
  printf "K_SVD=%s\n%s\n" $K "$EXTRA" > $W/final_meta.txt
  touch $W/FINAL_CACHE_DONE
fi
echo "=== $NAME caches done $(date '+%F %T')"
touch $W/FAM_DONE
