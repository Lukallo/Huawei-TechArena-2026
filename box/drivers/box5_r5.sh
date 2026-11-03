#!/usr/bin/env bash
# R5 (box5, laptop 3 Nov 06:56): sphere-dimension sweep for the sphfit taste block on the K16 lineage.
# Production = SPH_D 8 (box/work/k16). Per D in the list: lineage box/work/k16d<D> = K16's fine-tune vectors (ft_*, linked:
# they don't depend on D) + sphfit.py at SPH_D=D for days 1-4 + pipeline.py val (fam2.sh BASE flags, SPH_D=D, own run dir so
# valpred_*/best_iter.txt never collide) + box/family.py val (k24g/tsfx recipe, SEEDS 1,2). Control: family.py val on the
# D=8 K16 cache. Each family: standalone AUC + box/pretest.py over combo10bag4 (the shipped 06:45 file's val side).
# Val only; finals only for a D that beats D=8 over combo10.
#   nohup bash box/drivers/box5_r5.sh "6 10 12 16" > box/logs/box5_r5.log 2>&1 &
set -uo pipefail
B=$(cd "$(dirname "$0")/../.." && pwd -P); cd $B; . .venv/bin/activate
DS=${1:-"6 10 12 16"}; K=16; SRC=$B/box/work/k16; BASE10=box/work/combo10/combo10bag4_va.npy
FT="FT_LOGW=0.3 FT_EPOCHS=16"
BASEF="PSKIP=1 BACKBONE=1 BB_COL=postU_pclick UCU=1 JOINT=1 POST_FIT=1 POST_ITEM=1 POST=1 RATES=1 NOCAL=1 OE=1 KAPPA=1 SPH=1 BAG=1 MF=1 FT=1 EV=1 CACHE_X=1 TARGETS=all SPHFIT=1 PIPE_SEED=3 $FT"
say() { echo "$(date -u '+%F %T') UTC $*"; }
lineage() {   # D
  D=$1; W=$B/box/work/k16d$D; mkdir -p $W/run
  for f in train eval meta; do [ -e $W/$f.npz ] || ln -s $B/data/$f.npz $W/$f.npz; done
  for f in $SRC/ft_*.npz; do [ -e $W/$(basename $f) ] || ln -s $f $W/$(basename $f); done
  for d in 1 2 3 4; do c=$((1737331200 + d * 86400))
    [ -f $W/sphfit_c${c}_k${K}_lw.npy ] || env DATA_DIR=$W VAL_DAY=$d K_SVD=$K SPH_D=$D $FT N_THREADS=4 OMP_NUM_THREADS=4 \
        python sphfit.py > $W/prep_sph_d$d.log 2>&1 &
  done; wait
  for d in 1 2 3 4; do c=$((1737331200 + d * 86400)); [ -f $W/sphfit_c${c}_k${K}_lw.npy ] || { say "D$D sphfit day $d FAILED"; return 1; }; done
  python -c "import numpy as np; v=np.load('$W/sphfit_c1737676800_k${K}_lw.npy'); assert v.shape[1]==$D, v.shape; print('  D$D sphfit dim', v.shape)"
  say "D$D sphfit done ($(grep -h 'within' $W/prep_sph_d4.log | tail -1 | cut -c1-90))"
  [ -f $W/VAL_CACHE_DONE ] || { (cd $W/run && env $BASEF SPH_D=$D K_SVD=$K VAL_DAY=4 CACHE_PRE=v_ N_THREADS=8 OMP_NUM_THREADS=8 \
        OPENBLAS_NUM_THREADS=8 MKL_NUM_THREADS=8 DATA_DIR=$W python $B/box/drivers/box4_peak.py python $B/pipeline.py val > $W/val.log 2>&1) \
        && [ -f $W/v_Xva.npy ] && touch $W/VAL_CACHE_DONE; }
  [ -f $W/VAL_CACHE_DONE ] || { say "D$D val cache FAILED ($W/val.log)"; return 1; }
  say "D$D val cache done ($(grep -h 'VAL bag AUC' $W/val.log | tail -1))"
  fam $W box5_r5d$D
}
fam() {       # DIR NAME: family.py val + standalone + pretest over combo10bag4
  [ -f $1/fam_$2_VAL_DONE ] || env MODE=val DIR=$1 NAME=$2 SEEDS=1,2 N_THREADS=16 OMP_NUM_THREADS=16 BOX_SLOTS=6 \
      python box/drivers/box5_rss.py python box/family.py > box/logs/box5_fam_$2.log 2>&1
  grep -E "VAL |box5_rss" box/logs/box5_fam_$2.log | sed 's/cmd=.*//'
  python box/pretest.py --name $2_vs_combo10bag4 --val $1/fam_$2_pva_bag.npy --val-rows $1/fam_$2_Rva.npy --base $BASE10 \
      > box/logs/box5_pretest_$2.log 2>&1
  echo "  $2: $(grep -h -E 'alone|PRETEST' box/logs/box5_pretest_$2.log | tr '\n' ' ')"
}
say "R5 start: D in [$DS] + D=8 control"
fam $SRC box5_r5d8 &
for D in $DS; do lineage $D & done
wait
say "R5 val done"
