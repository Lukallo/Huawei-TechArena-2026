#!/usr/bin/env bash
# box6 copy of box/item2cols.sh: identical except /usr/bin/time -v -> box/drivers/box6_peak.py (no GNU time here) and the message sender.
# R11 FAST LANE (box3, 3 Nov): a new ITEM-vector set -> production columns -> family + G6 -> pretest over combo10bag4, ~30 min.
#
#   bash box/item2cols.sh <V_tag> [VEC_DIR]        e.g.  bash box/item2cols.sh _avgsals
#   FINAL=1 bash box/item2cols.sh <V_tag> [VEC_DIR]  also builds the final cache + family finals (only after a val pass)
#
# Input: sphere-8 item vectors sphfit_c<cut>_k24<V_tag>.npy, one per cutoff, in VEC_DIR (default box/work/k24). Val needs the
#   cutoffs of days 1-4 (c = 1737417600 + 86400*(d-1) for d = 1..4); FINAL=1 needs days 1-7. Each file must be fitted ONLY on data
#   strictly before its cutoff (the caller's leak responsibility; this script only checks presence and shape (50000, 8)).
# What it does (production recipe, only SPHFIT_TAG changes; same BASE flags as box/drivers/fam2.sh):
#   1. lineage dir box/work/i2c<V_tag>: links train/eval/meta npz + the K24 fine-tune files + sphfit _lw AND <V_tag> vectors from
#      box/work/k24 / VEC_DIR (so no prep step reruns);
#   2. pipeline.py val (VAL_DAY=4, CACHE_PRE=v_) with SPHFIT=1 SPHFIT_TAG=<V_tag>  (~21 min; the step that dominates);
#   3. box/box3_famx.py = family.py (exposure Q11+Q23, backbone init, bag configs, n* on val) + the G6 block (box3_g5_extra G6=1
#      val file, rows asserted against this cache), SEEDS 1,2 (~6 min);
#   4. box/gate.py gate (vs pool + kept) and box/pretest.py over combo10bag4's val side (addition), ~1 min;
#   5. writes box/logs/i2c<V_tag>.summary and appends one line to box/MESSAGES.md (-> laptop), committed + pushed.
# Control: `bash box/item2cols.sh _lw` (production vectors) must come out ~0 over combo10bag4. Compare any tag with that control.
# Peak RAM ~8 GB (val cache) / ~8 GB (family). Runs from the repo root of a box with box/work/k24 built by fam2.sh k24 24.
set -euo pipefail
cd "$(dirname "$0")/../.."; . .venv/bin/activate
TAG=${1:?usage: item2cols.sh <V_tag> [VEC_DIR]}; VD=${2:-box/work/k24}; S=box/work/k24; W=box/work/i2c$TAG; K=24
B3=box/work/box3; G6X=${G6X:-$B3/g6x_val.npz}
BASEC=${BASEC:-$B3/repro/c10b4/combo10bag4_va.npy}                 # combo10bag4 val side (pool va_rowidx order)
NAME=i2c${TAG}_g6; LOG=box/logs/i2c$TAG; mkdir -p $W box/logs
say() { echo "$(date -u '+%F %T') UTC $*"; }
FT="FT_LOGW=0.3 FT_EPOCHS=16"
BASE="PSKIP=1 BACKBONE=1 BB_COL=postU_pclick UCU=1 JOINT=1 POST_FIT=1 POST_ITEM=1 POST=1 RATES=1 NOCAL=1 OE=1 KAPPA=1 SPH=1 BAG=1 MF=1 FT=1 EV=1 CACHE_X=1 TARGETS=all SPHFIT=1 PIPE_SEED=3 $FT"
NDAYS=4; [ "${FINAL:-0}" = 1 ] && NDAYS=7
# 0. inputs
for d in $(seq 1 $NDAYS); do c=$((1737331200 + d * 86400)); f=$VD/sphfit_c${c}_k${K}${TAG}.npy
  [ -f $f ] || { echo "MISSING $f"; exit 1; }
  python -c "import numpy as np,sys; v=np.load('$f'); assert v.shape==(50000,8) and np.isfinite(v).all(), v.shape" || { echo "BAD $f"; exit 1; }
done
[ -f $G6X ] && [ -f $BASEC ] || { echo "MISSING G6X=$G6X or BASEC=$BASEC"; exit 1; }
say "item2cols $TAG: vectors OK ($NDAYS days) from $VD"
# 1. lineage dir
for f in $S/train.npz $S/eval.npz $S/meta.npz $S/ft_c*_k24_*.npz $S/sphfit_c*_k24_lw.npy; do ln -sf $(pwd -P)/$f $W/$(basename $f); done
for f in $VD/sphfit_c*_k${K}${TAG}.npy; do ln -sf $(cd $(dirname $f) && pwd -P)/$(basename $f) $W/$(basename $f); done
# 2. val cache
if [ ! -f $W/VAL_CACHE_DONE ]; then
  say "val cache ..."
  OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8 MKL_NUM_THREADS=8 python box/drivers/box6_peak.py env $BASE SPHFIT_TAG=$TAG K_SVD=$K VAL_DAY=4 CACHE_PRE=v_ \
    N_THREADS=${PT:-16} DATA_DIR=$W python pipeline.py val > $LOG.val.log 2>&1
  [ -f $W/v_Xva.npy ] && touch $W/VAL_CACHE_DONE
fi
cmp -s $S/v_Rtr.npy $W/v_Rtr.npy && cmp -s $S/v_Rva.npy $W/v_Rva.npy || { echo "cache rows differ from box/work/k24"; exit 1; }
say "val cache done (rows = k24's)"
# 3. family + G6, seeds 1,2
FEXTRA=$G6X MODE=val DIR=$W NAME=$NAME SEEDS=1,2 N_THREADS=${NT:-64} python box/drivers/box6_peak.py python box/box3_famx.py > $LOG.fam.log 2>&1
# 4. gates
python box/gate.py gate --name $NAME --val $W/fam_${NAME}_pva_bag.npy --val-rows $W/fam_${NAME}_Rva.npy > $LOG.gate.log 2>&1 || true
python box/pretest.py --name ${NAME}_c10b4 --val $W/fam_${NAME}_pva_bag.npy --val-rows $W/fam_${NAME}_Rva.npy --base $BASEC > $LOG.pretest.log 2>&1 || true
BAG=$(grep -oE "bag AUC [0-9.]+" $LOG.fam.log | tail -1); GATE=$(grep -E "^GATE" $LOG.gate.log | tail -1); PT_=$(grep -E "^PRETEST" $LOG.pretest.log | tail -1)
ALONE=$(grep -oE "alone [0-9.]+ +within-event Spearman vs base [0-9.]+" $LOG.pretest.log | head -1)
printf "%s\n%s\n%s\n%s\n" "$BAG" "$ALONE" "$GATE" "$PT_" | tee $LOG.summary
# 5. finals (optional)
if [ "${FINAL:-0}" = 1 ]; then
  mkdir -p $W/F $W/l1; for f in $W/*.npz $W/sphfit_*.npy; do [ -e $W/F/$(basename $f) ] || ln -s ../$(basename $f) $W/F/$(basename $f); done
  OMP_NUM_THREADS=8 python box/drivers/box6_peak.py env $BASE SPHFIT_TAG=$TAG K_SVD=$K N_THREADS=${PT:-16} DATA_DIR=$W/F PRED_OUT=$W/l1/sf_ev.npy python pipeline.py final > $LOG.final.log 2>&1
  for f in $W/F/final_*; do ln -sf F/$(basename $f) $W/$(basename $f); done; printf "K_SVD=%s\nSPHFIT_TAG=%s\n" $K $TAG > $W/final_meta.txt
  G6F=${G6X/_val/_final}; FEXTRA=$G6F MODE=final DIR=$W NAME=$NAME SEEDS=1,2 N_THREADS=${NT:-64} python box/box3_famx.py > $LOG.famfinal.log 2>&1
  say "finals: $W/l1/fam_${NAME}_ev.npy (rows $W/final_Rev.npy)"
fi
# 6. post
if [ "${POST:-1}" = 1 ]; then
  git pull -q --rebase origin claude-dev || true
  echo "$(date -u '+%Y-%m-%d %H:%M') UTC | osprey (box6) → laptop | item2cols (box6 run of box/item2cols.sh) $TAG (K24 production family + G6, seeds 1,2): $BAG | $ALONE | ${GATE#GATE } | ${PT_#PRETEST } (control: item2cols _lw)" >> box/MESSAGES.md
  git add box/MESSAGES.md box/gate_log.tsv box/pretest_log.tsv && git commit -qm "msg: osprey → laptop (item2cols $TAG)" && git push -q origin claude-dev || true
fi
say "item2cols $TAG done"
