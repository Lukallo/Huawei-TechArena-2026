#!/usr/bin/env bash
# R10 with warm-up weight WW (tag WT, e.g. WW=1.5 WT=1.5) on box5's K16 + K20 lineages (laptop 3 Nov 07:36): osprey's best arm umix_nc w1.0 (box/osprey_sphfit_r10.py, 3d1f9e3),
# then box3's R11 fast lane generalised to any lineage (= box/item2cols.sh steps 1-4 with S/K/G6X/BASEC as parameters).
#   WW=1.5 WT=1.5 nohup bash box/drivers/box5_r10w.sh "k16 k20" > box/logs/box5_r10w1.5.log 2>&1 &
# Per lineage L (K = 16/20):
#   1. R10 vectors per val cutoff d1-4: R10_MODE=umix_nc SF_WARM_W=$WW -> box/work/L/sphfit_c<c>_k<K>_lw_r10umix_nc_w1.npy
#      (each fitted only on data before its own cutoff, as sphfit.py; shape (50000, 8) asserted);
#   2. lineage box/work/i2c_r10_L: links L's train/eval/meta + ft_* + sphfit _lw and _r10 vectors; pipeline.py val with fam2 BASE
#      flags + SPHFIT_TAG=_lw_r10umix_nc_w1 from its own run dir; cache rows asserted equal to L's;
#   3. box/box3_famx.py (family.py + G6 block, FEXTRA = L's box5_g6x_val.npz), SEEDS 1,2 -> box5_r10_L_g6;
#   4. gates: box/gate.py vs pool + kept, box/pretest.py over combo10bag4 (box/work/combo10/combo10bag4_va.npy).
# Controls (same recipe on the production _lw vectors, already built): box5_k16g6 / box5_k20g6 -> pretest over combo10bag4 too.
set -uo pipefail
B=$(cd "$(dirname "$0")/../.." && pwd -P); cd $B; . .venv/bin/activate
LS=${1:-"k16 k20"}; WW=${WW:?}; WT=${WT:?}; TAG=_lw_r10umix_nc_w$WT; BASEC=box/work/combo10/combo10bag4_va.npy
FT="FT_LOGW=0.3 FT_EPOCHS=16"
BASE="PSKIP=1 BACKBONE=1 BB_COL=postU_pclick UCU=1 JOINT=1 POST_FIT=1 POST_ITEM=1 POST=1 RATES=1 NOCAL=1 OE=1 KAPPA=1 SPH=1 BAG=1 MF=1 FT=1 EV=1 CACHE_X=1 TARGETS=all SPHFIT=1 PIPE_SEED=3 $FT"
say() { echo "$(date -u '+%F %T') UTC $*"; }
pre() { python box/pretest.py --name $1_c10b4 --val $2 --val-rows $3 --base $BASEC > box/logs/box5_pretest_$1.log 2>&1 || true
  echo "  $1 over combo10bag4: $(grep -h -E 'alone|^PRETEST' box/logs/box5_pretest_$1.log | tr '\n' ' ')"; }
lane() {
  L=$1; K=${L#k}; S=$B/box/work/$L; W=$B/box/work/i2c_r10w${WT}_$L; N=box5_r10w${WT}_${L}_g6; mkdir -p $W/run
  for d in 1 2 3 4; do c=$((1737331200 + d * 86400))
    [ -f $S/sphfit_c${c}_k${K}${TAG}.npy ] || env PYTHONPATH=$B DATA_DIR=$S VAL_DAY=$d K_SVD=$K $FT R10_MODE=umix_nc SF_WARM_W=$WW \
      N_THREADS=8 OMP_NUM_THREADS=8 python box/osprey_sphfit_r10.py > box/logs/box5_r10w${WT}_${L}_sph_d$d.log 2>&1 &
  done; wait
  for d in 1 2 3 4; do c=$((1737331200 + d * 86400))
    python -c "import numpy as np; v=np.load('$S/sphfit_c${c}_k${K}${TAG}.npy'); assert v.shape==(50000,8) and np.isfinite(v).all(), v.shape" \
      || { say "$L R10 vectors day $d BAD/MISSING (box/logs/box5_r10w${WT}_${L}_sph_d$d.log)"; return 1; }
  done
  say "$L R10 vectors done (day 4: $(grep -h 'best dev' box/logs/box5_r10w${WT}_${L}_sph_d4.log | tail -1 | cut -c1-80))"
  for f in $S/train.npz $S/eval.npz $S/meta.npz $S/ft_c*_k${K}_*.npz $S/sphfit_c*_k${K}_lw.npy $S/sphfit_c*_k${K}${TAG}.npy; do
    ln -sf $(readlink -f $f) $W/$(basename $f); done
  [ -f $W/VAL_CACHE_DONE ] || { (cd $W/run && env $BASE SPHFIT_TAG=$TAG K_SVD=$K VAL_DAY=4 CACHE_PRE=v_ N_THREADS=16 OMP_NUM_THREADS=8 \
      OPENBLAS_NUM_THREADS=8 MKL_NUM_THREADS=8 DATA_DIR=$W python $B/box/drivers/box4_peak.py python $B/pipeline.py val > $W/val.log 2>&1) \
      && [ -f $W/v_Xva.npy ] && touch $W/VAL_CACHE_DONE; }
  [ -f $W/VAL_CACHE_DONE ] || { say "$L val cache FAILED ($W/val.log)"; return 1; }
  cmp -s $S/v_Rtr.npy $W/v_Rtr.npy && cmp -s $S/v_Rva.npy $W/v_Rva.npy || { say "$L cache rows differ from $S"; return 1; }
  say "$L val cache done, rows = $L's ($(grep -h 'VAL LightGBM AUC' $W/val.log | tail -1); $L _lw: $(grep -h 'VAL LightGBM AUC' $S/val.log | tail -1 | cut -c12-60))"
  FEXTRA=$S/box5_g6x_val.npz MODE=val DIR=$W NAME=$N SEEDS=1,2 N_THREADS=32 OMP_NUM_THREADS=32 \
    python box/drivers/box5_rss.py python box/box3_famx.py > box/logs/box5_fam_$N.log 2>&1
  grep -E "VAL |box5_rss" box/logs/box5_fam_$N.log | sed 's/cmd=.*//'
  python box/gate.py gate --name $N --val $W/fam_${N}_pva_bag.npy --val-rows $W/fam_${N}_Rva.npy > box/logs/box5_gate_$N.log 2>&1 || true
  echo "  $N vs pool + kept: $(grep -h -E 'alone|^GATE' box/logs/box5_gate_$N.log | tr '\n' ' ')"
  pre $N $W/fam_${N}_pva_bag.npy $W/fam_${N}_Rva.npy
}
say "R10 box5 w$WW [$LS] start"   # controls: box5_k16g6 / box5_k20g6 (see box5_r10.sh), +0.00000 over combo10bag4
for L in $LS; do lane $L & done; wait
say "R10 box5 w$WW done"
