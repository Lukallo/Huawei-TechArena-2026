#!/usr/bin/env bash
# box6 copy of fam2.sh: identical except /usr/bin/time -v -> box/drivers/box6_peak.py (no GNU time on box6).
# fam.sh v2: same lineage build, but the VAL_DAY=4 cache and the final cache run concurrently (the pipeline feature
# build is ~1-2 cores, so they overlap well). Adopts a lineage whose old fam.sh driver was killed: waits for orphaned
# prep processes, and for an orphaned `pipeline.py val` instead of restarting it.
#   nohup bash box/drivers/fam2.sh NAME K "EXTRA ENV" > box/logs/fam_NAME.log 2>&1 &
# Final cache is built in box/work/NAME/F (own DATA_DIR, symlinked prep files) and then linked into box/work/NAME.
# Done markers: box/work/NAME/VAL_CACHE_DONE, FINAL_CACHE_DONE, FAM_DONE
set -e
cd "$(dirname "$0")/../.."
NAME=$1; K=$2; EXTRA=${3:-}
W=box/work/$NAME; mkdir -p $W/F
for f in train eval meta; do [ -e $W/$f.npz ] || ln -s ../../../data/$f.npz $W/$f.npz; done
. .venv/bin/activate
FT="FT_LOGW=0.3 FT_EPOCHS=16"
BASE="PSKIP=1 BACKBONE=1 BB_COL=postU_pclick UCU=1 JOINT=1 POST_FIT=1 POST_ITEM=1 POST=1 RATES=1 NOCAL=1 OE=1 KAPPA=1 SPH=1 BAG=1 MF=1 FT=1 EV=1 CACHE_X=1 TARGETS=all SPHFIT=1 PIPE_SEED=3 $FT"
pids_dd() { for p in $(pgrep -f "^python $1" || true); do tr '\0' '\n' < /proc/$p/environ 2>/dev/null | grep -qx "DATA_DIR=$2" && echo $p; done; true; }
echo "=== $NAME K$K [$EXTRA] fam2 start $(date '+%F %T')"
while [ -n "$(pids_dd '(build_ft|sphfit)' $W)" ]; do sleep 30; done     # orphaned prep from an old driver
export DATA_DIR=$W OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4
prep_day() {
  d=$1; c=$((1737331200 + d * 86400))
  ls $W/ft_c${c}_k${K}_*.npz >/dev/null 2>&1 || env K_SVD=$K $FT $EXTRA N_THREADS=4 python build_ft.py $d > $W/prep_ft_d$d.log 2>&1
  [ -f $W/sphfit_c${c}_k${K}_lw.npy ] || env VAL_DAY=$d K_SVD=$K $FT $EXTRA N_THREADS=4 python sphfit.py > $W/prep_sph_d$d.log 2>&1
  echo "  prep day$d done $(date +%T)"
}
pids=""; for d in 1 2 3 4 5 6 7; do prep_day $d & pids="$pids $!"; done
for p in $pids; do wait $p; done
export OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8 MKL_NUM_THREADS=8
val() {
  [ -f $W/VAL_CACHE_DONE ] && return
  o=$(pids_dd 'pipeline.py val' $W)
  if [ -n "$o" ]; then
    echo "  adopting running val pipeline $o"; while kill -0 $o 2>/dev/null; do sleep 30; done
  else
    python box/drivers/box6_peak.py env $BASE $EXTRA K_SVD=$K VAL_DAY=4 CACHE_PRE=v_ N_THREADS=8 python pipeline.py val > $W/val.log 2>&1
  fi
  [ -f $W/v_Xva.npy ] && touch $W/VAL_CACHE_DONE && echo "  val cache done $(date +%T)"
}
final() {
  [ -f $W/FINAL_CACHE_DONE ] && return
  for f in $W/train.npz $W/eval.npz $W/meta.npz $W/ft_*.npz $W/sphfit_*.npy; do [ -e $W/F/$(basename $f) ] || ln -s ../$(basename $f) $W/F/$(basename $f); done
  mkdir -p $W/l1
  python box/drivers/box6_peak.py env $BASE $EXTRA K_SVD=$K N_THREADS=8 DATA_DIR=$W/F PRED_OUT=$W/l1/sf_ev.npy python pipeline.py final > $W/final.log 2>&1
  for f in $W/F/final_*; do ln -sf F/$(basename $f) $W/$(basename $f); done
  printf "K_SVD=%s\n%s\n" $K "$EXTRA" > $W/final_meta.txt
  touch $W/FINAL_CACHE_DONE; echo "  final cache done $(date +%T)"
}
val & v=$!; final & f=$!; wait $v; wait $f
echo "=== $NAME caches done $(date '+%F %T')"; touch $W/FAM_DONE
