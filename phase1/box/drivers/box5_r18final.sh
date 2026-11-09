#!/usr/bin/env bash
# R18 FINALS on box5 (laptop 3 Nov 10:10): eval sides for box5_r18_k16g6, box5_r18_k20g6 (family + G6) and box5_r18j40dk16 (J40d net
# on the R18 K16 cache). Same mixer as the val runs (box6_r18_model.pt, already applied d1-7 -> sphfit_c<c>_k<K>_lw_r18.npy), so the
# val and eval sides match. Per lineage L:
#   1. final cache in box/work/i2c_r18_L/F (links: train/eval/meta, ft_*, sphfit _lw + _lw_r18 d1-7), pipeline.py final with fam2 BASE
#      + SPHFIT_TAG=_lw_r18 from its own run dir; final_* linked into the lineage dir; final_meta.txt K_SVD=K; rows asserted = L's final rows;
#   2. family final: box/box3_famx.py MODE=final FEXTRA = L's box5_g6x_final.npz, SEEDS 1,2 (n* from the val run x 1.42);
#   3. K16 only: J40d final nets seeds 0,1 (EXPO = box/work/box5_j40d/mx_d_{ftr,fev}, rows = k16 final rows), 2-seed rank avg;
#   4. upload <name>_{ev,Rev}.npy (Rev = eval row index, final_Rev.npy), checked: all 529,390 eval rows once, finite.
#   nohup bash box/drivers/box5_r18final.sh "k16 k20" > box/logs/box5_r18final.log 2>&1 &
set -uo pipefail
B=$(cd "$(dirname "$0")/../.." && pwd -P); cd $B; . .venv/bin/activate
LS=${1:-"k16 k20"}; TAG=_lw_r18; FT="FT_LOGW=0.3 FT_EPOCHS=16"
BASE="PSKIP=1 BACKBONE=1 BB_COL=postU_pclick UCU=1 JOINT=1 POST_FIT=1 POST_ITEM=1 POST=1 RATES=1 NOCAL=1 OE=1 KAPPA=1 SPH=1 BAG=1 MF=1 FT=1 EV=1 CACHE_X=1 TARGETS=all SPHFIT=1 PIPE_SEED=3 $FT"
say() { echo "$(date -u '+%F %T') UTC $*"; }
upev() { python -c "
import numpy as np; v=np.load('$2'); R=np.load('$3'); n=len(np.load('data/eval.npz')['r_rowid'])
assert len(v)==len(R)==n and len(np.unique(R))==n and np.isfinite(v).all(), (len(v), len(R), n)" || { say "$1 ev CHECK FAILED"; return 1; }
  U=box/work/box5_upload; cp $2 $U/$1_ev.npy; cp $3 $U/$1_Rev.npy; for f in ev Rev; do python box/ghrel.py upload box-results $U/$1_$f.npy >/dev/null; done
  say "uploaded $1_{ev,Rev}"; }
fin() { L=$1; K=${L#k}; S=$B/box/work/$L; W=$B/box/work/i2c_r18_$L; N=box5_r18_${L}g6; mkdir -p $W/F $W/l1 $W/runF
  for d in 1 2 3 4 5 6 7; do c=$((1737331200 + d * 86400)); [ -f $W/sphfit_c${c}_k${K}${TAG}.npy ] && [ -e $W/sphfit_c${c}_k${K}_lw.npy ] \
      || { say "$L missing day $d vectors in $W"; return 1; }; done
  for f in $W/train.npz $W/eval.npz $W/meta.npz $W/ft_c*_k${K}_*.npz $W/sphfit_c*_k${K}_lw.npy $W/sphfit_c*_k${K}${TAG}.npy; do
    [ -e $W/F/$(basename $f) ] || ln -s $(readlink -f $f) $W/F/$(basename $f); done
  if [ ! -f $W/FINAL_CACHE_DONE ]; then
    (cd $W/runF && env $BASE SPHFIT_TAG=$TAG K_SVD=$K N_THREADS=16 OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8 MKL_NUM_THREADS=8 \
      DATA_DIR=$W/F PRED_OUT=$W/l1/sf_ev.npy python $B/box/drivers/box4_peak.py python $B/pipeline.py final > $W/final.log 2>&1) || { say "$L final cache FAILED ($W/final.log)"; return 1; }
    for f in $W/F/final_*; do ln -sf F/$(basename $f) $W/$(basename $f); done
    printf "K_SVD=%s\nSPHFIT_TAG=%s\n" $K $TAG > $W/final_meta.txt; touch $W/FINAL_CACHE_DONE
  fi
  cmp -s $S/final_Rtr.npy $W/final_Rtr.npy && cmp -s $S/final_Rev.npy $W/final_Rev.npy || { say "$L final rows differ from $S"; return 1; }
  say "$L final cache done, rows = $L's ($(grep -h 'Maximum resident' $W/final.log | tail -1 | tr -s ' '))"
  [ -f $W/fam_${N}_FINAL_DONE ] || FEXTRA=$S/box5_g6x_final.npz MODE=final DIR=$W NAME=$N SEEDS=1,2 N_THREADS=32 OMP_NUM_THREADS=32 \
      python box/drivers/box5_rss.py python box/box3_famx.py > box/logs/box5_famfinal_$N.log 2>&1
  tail -n 2 box/logs/box5_famfinal_$N.log | sed 's/cmd=.*//'
  upev $N $W/l1/fam_${N}_ev.npy $W/final_Rev.npy
  [ $L = k16 ] && j40dfin $W
}
j40dfin() { C=$1; T=box5_r18j40dk16; J=$B/box/work/box5_j40d; PK="python $B/box/drivers/box4_peak.py"
  net() { [ -f $C/${T}_ev_seed$1.npy ] || EXPO_TR=$J/mx_d_ftr.npy EXPO_EV=$J/mx_d_fev.npy LOSS=mnl SEED=$1 TAG=$T DATA_DIR=$C FINAL_K=16 \
      N_THREADS=22 $PK python box/box3_mnlx.py final > box/logs/${T}_final_s$1.log 2>&1; }
  net 0 & net 1 & wait
  python -c "
import numpy as np; from scipy.stats import rankdata
C='$C/'; T='$T'; e0,e1=(np.load(C+f'{T}_ev_seed{s}.npy') for s in (0,1)); np.save(C+f'{T}_ev.npy',(rankdata(e0)+rankdata(e1))/(2*len(e0)))
print('  $T final seed corr', round(np.corrcoef(rankdata(e0),rankdata(e1))[0,1],4))"
  upev $T $C/${T}_ev.npy $C/final_Rev.npy
}
say "R18 finals box5 [$LS] start"
for L in $LS; do fin $L & done; wait
say "R18 finals box5 done"
