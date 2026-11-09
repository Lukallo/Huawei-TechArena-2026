#!/usr/bin/env bash
# box1 (laptop 3 Nov 10:10): R18 twin of box4_k24g6 = box4's K24 family recipe (box3_famx.py + G6 extras, SEEDS 5,6) with the
# sphfit item vectors swapped for R18g (days 1-4 _r18gb1, days 5-7 _r18g; one lineage, linked in box/work/r18tw as _r18tw).
# Same pipeline BASE flags as box/item2cols.sh. Val cache, final cache and both G6 extras run in parallel; family val -> gate +
# pretest (over combo10bag4) -> family final -> upload box1_k24g6r18_{va,Rva,ev,Rev}.npy to box-results.
#   nohup bash box/drivers/r18tw.sh > box/logs/r18tw.log 2>&1 &
set -uo pipefail
cd "$(dirname "$0")/../.."; . .venv/bin/activate
TAG=${TAG:-_r18tw}; VD=${VD:-box/work/r18tw}; S=box/work/k24; W=box/work/i2c$TAG; K=24; N=${N:-box1_k24g6r18}; LOG=box/logs/i2c${TAG}tw
mkdir -p $W/F $W/l1
running() { for p in $(pgrep -f "^python pipeline.py"); do tr "\0" "\n" < /proc/$p/environ 2>/dev/null | grep -qx "DATA_DIR=$1" && return 0; done; return 1; }
say() { echo "$(date -u '+%F %T') UTC $*"; }
BASE="PSKIP=1 BACKBONE=1 BB_COL=postU_pclick UCU=1 JOINT=1 POST_FIT=1 POST_ITEM=1 POST=1 RATES=1 NOCAL=1 OE=1 KAPPA=1 SPH=1 BAG=1 MF=1 FT=1 EV=1 CACHE_X=1 TARGETS=all SPHFIT=1 PIPE_SEED=3 FT_LOGW=0.3 FT_EPOCHS=16"
for f in $S/train.npz $S/eval.npz $S/meta.npz $S/ft_c*_k24_*.npz $S/sphfit_c*_k24_lw.npy; do ln -sf $(pwd -P)/$f $W/$(basename $f); done
for f in $VD/sphfit_c*_k24$TAG.npy; do ln -sf $(readlink -f $f) $W/$(basename $f); done
for f in $W/*.npz $W/sphfit_*.npy; do ln -sf ../$(basename $f) $W/F/$(basename $f); done
say "start"
export OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8 MKL_NUM_THREADS=8
[ -f $W/VAL_CACHE_DONE ] || running $W || ( env $BASE SPHFIT_TAG=$TAG K_SVD=$K VAL_DAY=4 CACHE_PRE=v_ N_THREADS=16 DATA_DIR=$W python pipeline.py val > $LOG.val.log 2>&1 && touch $W/VAL_CACHE_DONE ) &
[ -f $W/FINAL_CACHE_DONE ] || running $W/F || ( env $BASE SPHFIT_TAG=$TAG K_SVD=$K N_THREADS=16 DATA_DIR=$W/F PRED_OUT=$W/l1/sf_ev.npy python pipeline.py final > $LOG.final.log 2>&1 && touch $W/FINAL_CACHE_DONE ) &
if [ "${G6WAIT:-1}" = 1 ]; then until [ -f box/work/k24/g6x_val.npz ] && [ -f box/work/k24/g6x_final.npz ] && ! pgrep -f "^python -u box/box3_g5_extra.py" >/dev/null; do sleep 30; done; fi
for M in val final; do
  [ -f box/work/k24/g6x_$M.npz ] || G6=1 MODE=$M CACHE=$S OUT=box/work/k24/g6x_$M.npz python -u box/box3_g5_extra.py > $LOG.g6x_$M.log 2>&1 &
done
until [ -f $W/VAL_CACHE_DONE ] && [ -f box/work/k24/g6x_val.npz ] && ! pgrep -f "^python -u box/box3_g5_extra.py" >/dev/null; do sleep 20; done
cmp -s $S/v_Rtr.npy $W/v_Rtr.npy && cmp -s $S/v_Rva.npy $W/v_Rva.npy || { say "cache rows differ from k24"; exit 1; }
[ -f $W/VAL_UPLOADED ] || { FEXTRA=box/work/k24/g6x_val.npz MODE=val DIR=$W NAME=$N SEEDS=5,6 N_THREADS=48 python box/box3_famx.py > $LOG.fam.log 2>&1 || { say "fam val FAILED"; exit 1; }
python box/gate.py gate --name $N --val $W/fam_${N}_pva_bag.npy --val-rows $W/fam_${N}_Rva.npy > $LOG.gate.log 2>&1
python box/pretest.py --name ${N}_c10b4 --val $W/fam_${N}_pva_bag.npy --val-rows $W/fam_${N}_Rva.npy > $LOG.pretest.log 2>&1
U=box/work/${N}_up; mkdir -p $U; cp $W/fam_${N}_pva_bag.npy $U/${N}_va.npy; cp $W/fam_${N}_Rva.npy $U/${N}_Rva.npy
for f in va Rva; do python box/ghrel.py upload box-results $U/${N}_$f.npy; done
grep -oE "bag AUC [0-9.]+" $LOG.fam.log | tail -1; grep -E "^GATE" $LOG.gate.log | tail -1; grep -E "^PRETEST|alone" $LOG.pretest.log | head -3
touch $W/VAL_UPLOADED; say "val uploaded"; }
until [ -f $W/FINAL_CACHE_DONE ] && [ -f box/work/k24/g6x_final.npz ]; do running $W/F || [ -f $W/FINAL_CACHE_DONE ] || { sleep 60; [ -f $W/FINAL_CACHE_DONE ] || { say "final cache died"; exit 1; }; }; sleep 30; done
for f in $W/F/final_*; do ln -sf F/$(basename $f) $W/$(basename $f); done; printf "K_SVD=%s\nSPHFIT_TAG=%s\n" $K $TAG > $W/final_meta.txt
FEXTRA=box/work/k24/g6x_final.npz MODE=final DIR=$W NAME=$N SEEDS=5,6 N_THREADS=48 python box/box3_famx.py > $LOG.famfinal.log 2>&1 || { say "fam final FAILED"; exit 1; }
cp $W/l1/fam_${N}_ev.npy $U/${N}_ev.npy; cp $W/final_Rev.npy $U/${N}_Rev.npy
for f in ev Rev; do python box/ghrel.py upload box-results $U/${N}_$f.npy; done
touch $W/FINAL_UPLOADED; say "final uploaded"
