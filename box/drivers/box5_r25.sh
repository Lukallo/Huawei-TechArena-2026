#!/usr/bin/env bash
# R25 on box5's K16 + K20 (laptop 3 Nov 10:15): V = unit(0.65 R18g + 0.0875 align(sALS16) + 0.2625 align(l1PQ)) per cutoff
# (box/r25_sals_any.py + box/r25_build.py; the sALS fits read only train.npz, so they are fitted ONCE per cutoff d1-7 and shared;
# R18g = box5's guarded R18 vectors sphfit_c<c>_k<K>_lw_r18.npy) -> sphfit_c<c>_k<K>_lw_r25.npy d1-7, then the same fast lane +
# J40d-K16 net as box5_r18.sh (names box5_r25_k16g6 / box5_r25_k20g6 / box5_r25j40dk16, val sides uploaded).
#   nohup bash box/drivers/box5_r25.sh "k16 k20" > box/logs/box5_r25.log 2>&1 &
set -uo pipefail
B=$(cd "$(dirname "$0")/../.." && pwd -P); cd $B; . .venv/bin/activate
LS=${1:-"k16 k20"}; TAG=_lw_r25; BASEC=box/work/combo10/combo10bag4_va.npy; F=$B/box/work/box5_r25; mkdir -p $F
FT="FT_LOGW=0.3 FT_EPOCHS=16"
BASE="PSKIP=1 BACKBONE=1 BB_COL=postU_pclick UCU=1 JOINT=1 POST_FIT=1 POST_ITEM=1 POST=1 RATES=1 NOCAL=1 OE=1 KAPPA=1 SPH=1 BAG=1 MF=1 FT=1 EV=1 CACHE_X=1 TARGETS=all SPHFIT=1 PIPE_SEED=3 $FT"
say() { echo "$(date -u '+%F %T') UTC $*"; }
pre() { python box/pretest.py --name $1_c10b4 --val $2 --val-rows $3 --base $BASEC > box/logs/box5_pretest_$1.log 2>&1 || true
  echo "  $1 over combo10bag4: $(grep -h -E 'alone|^PRETEST' box/logs/box5_pretest_$1.log | tr '\n' ' ')"; }
up() { U=box/work/box5_upload; cp $2 $U/$1_va.npy; cp $3 $U/$1_Rva.npy; for f in va Rva; do python box/ghrel.py upload box-results $U/$1_$f.npy >/dev/null; done; echo "  uploaded $1_{va,Rva}"; }
fits() {   # lineage-independent sALS fits per cutoff (they read only train.npz), shared by K16/K20
  for d in 1 2 3 4 5 6 7; do c=$((1737331200 + d * 86400))
    [ -f $F/sals16_c$c.npy ] || OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4 python box/r25_sals_any.py $B/box/work/k16 $c 0.25 rand $F/sals16_c$c.npy > box/logs/box5_r25_sals16_d$d.log 2>&1 &
    [ -f $F/l1pq_c$c.npy ] || OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4 python box/r25_sals_any.py $B/box/work/k16 $c 0.1 svd $F/l1pq_c$c.npy > box/logs/box5_r25_l1pq_d$d.log 2>&1 &
  done; wait
  for d in 1 2 3 4 5 6 7; do c=$((1737331200 + d * 86400)); [ -f $F/sals16_c$c.npy ] && [ -f $F/l1pq_c$c.npy ] || { say "sALS fit day $d FAILED"; return 1; }; done
  say "sALS fits d1-7 OK"; }
apply() { L=$1; K=${L#k}
  for d in 1 2 3 4 5 6 7; do c=$((1737331200 + d * 86400)); o=$B/box/work/$L/sphfit_c${c}_k${K}${TAG}.npy
    [ -f $o ] || python box/r25_build.py $B/box/work/$L $c $B/box/work/$L/sphfit_c${c}_k${K}_lw_r18.npy $F/sals16_c$c.npy $F/l1pq_c$c.npy $o > box/logs/box5_r25_build_${L}_d$d.log 2>&1
    python -c "import numpy as np; v=np.load('$o'); assert v.shape==(50000,8) and np.isfinite(v).all(), v.shape" || { say "$L build day $d BAD"; return 1; }
  done; say "$L R25 vectors d1-7 OK ($(grep -h saved box/logs/box5_r25_build_${L}_d4.log | grep -oE 'cos to R18g [0-9.]+'))"; }
lane() { L=$1; K=${L#k}; S=$B/box/work/$L; W=$B/box/work/i2c_r25_$L; N=box5_r25_${L}g6; mkdir -p $W/run
  for f in $S/train.npz $S/eval.npz $S/meta.npz $S/ft_c*_k${K}_*.npz $S/sphfit_c*_k${K}_lw.npy $S/sphfit_c*_k${K}${TAG}.npy; do ln -sf $(readlink -f $f) $W/$(basename $f); done
  [ -f $W/VAL_CACHE_DONE ] || { (cd $W/run && env $BASE SPHFIT_TAG=$TAG K_SVD=$K VAL_DAY=4 CACHE_PRE=v_ N_THREADS=16 OMP_NUM_THREADS=8 \
      OPENBLAS_NUM_THREADS=8 MKL_NUM_THREADS=8 DATA_DIR=$W python $B/box/drivers/box4_peak.py python $B/pipeline.py val > $W/val.log 2>&1) \
      && [ -f $W/v_Xva.npy ] && touch $W/VAL_CACHE_DONE; }
  [ -f $W/VAL_CACHE_DONE ] || { say "$L val cache FAILED ($W/val.log)"; return 1; }
  cmp -s $S/v_Rtr.npy $W/v_Rtr.npy && cmp -s $S/v_Rva.npy $W/v_Rva.npy || { say "$L cache rows differ"; return 1; }
  say "$L val cache done ($(grep -h 'VAL LightGBM AUC' $W/val.log | tail -1); _lw: $(grep -h 'VAL LightGBM AUC' $S/val.log | tail -1 | grep -oE 'AUC: [0-9.]+'))"
  FEXTRA=$S/box5_g6x_val.npz MODE=val DIR=$W NAME=$N SEEDS=1,2 N_THREADS=32 OMP_NUM_THREADS=32 python box/drivers/box5_rss.py python box/box3_famx.py > box/logs/box5_fam_$N.log 2>&1
  grep -E "VAL |box5_rss" box/logs/box5_fam_$N.log | sed 's/cmd=.*//'
  python box/gate.py gate --name $N --val $W/fam_${N}_pva_bag.npy --val-rows $W/fam_${N}_Rva.npy > box/logs/box5_gate_$N.log 2>&1 || true
  echo "  $N vs pool + kept: $(grep -h -E '^GATE' box/logs/box5_gate_$N.log)"
  pre $N $W/fam_${N}_pva_bag.npy $W/fam_${N}_Rva.npy; up $N $W/fam_${N}_pva_bag.npy $W/fam_${N}_Rva.npy
  [ $L = k16 ] && j40d $W
}
j40d() { C=$1; T=box5_r25j40dk16; J=$B/box/work/box5_j40d; PK="python $B/box/drivers/box4_peak.py"
  net() { [ -f $C/v_${T}_va_seed$1.npy ] || EXPO_TR=$J/mx_d_tr.npy EXPO_VA=$J/mx_d_va.npy LOSS=mnl SEED=$1 TAG=$T DATA_DIR=$C CACHE_PRE=v_ \
      N_THREADS=22 $PK python box/box3_mnlx.py val > box/logs/${T}_s$1.log 2>&1; }
  net 0 & net 1 & wait
  for s in 0 1; do echo "  $T s$s: $(grep -h 'val AUC' box/logs/${T}_s$s.log | tail -1 | grep -oE 'val AUC [0-9.]+') (prod j40dk16: $(grep -h 'val AUC' box/logs/box5_j40dk16_s$s.log | tail -1 | grep -oE '[0-9.]+$'))"; done
  python -c "
import numpy as np; from scipy.stats import rankdata
C='$C/'; T='$T'; a,b=(np.load(C+f'v_{T}_va_seed{s}.npy') for s in (0,1)); np.save(C+f'v_{T}_va.npy',(rankdata(a)+rankdata(b))/(2*len(a)))"
  pre $T $C/v_${T}_va.npy $C/v_Rva.npy
  g=box/logs/box5_gate_${T}_live8_plus_j40dk16.log
  bash box/drivers/box5_gate.sh box5_kept/kept_live8_plus_j40dk16.json gate --name ${T}_vs_live8_plus_j40dk16 --val $C/v_${T}_va.npy --val-rows $C/v_Rva.npy > $g 2>&1 || true
  echo "  $T replacement over kept + box5_j40dk16: $(grep -h -E '^GATE' $g)"
  up $T $C/v_${T}_va.npy $C/v_Rva.npy
}
say "R25 box5 [$LS] start"
fits || exit 1
for L in $LS; do apply $L || exit 1; done
for L in $LS; do lane $L & done; wait
say "R25 box5 done"
