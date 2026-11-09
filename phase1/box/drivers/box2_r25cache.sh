#!/usr/bin/env bash
# box2: R25 K24 val + final caches (production fam2.sh flags, only SPHFIT_TAG=_r25gb1 changes), for the J18 R25 twin (R40 swap map).
# Vectors: box1's sphfit_c<c>_k24_r25gb1.npy d1-7 in ../r25vec (box-results). ft files + train/eval/meta linked from box/work/k24.
cd "$(git rev-parse --show-toplevel)"; . .venv/bin/activate
TAG=_r25gb1; S=box/work/k24; W=box/work/i2c$TAG; VD=$(cd ../r25vec && pwd -P); mkdir -p $W/F $W/l1
for f in $S/train.npz $S/eval.npz $S/meta.npz $S/ft_c*_k24_*.npz $S/sphfit_c*_k24_lw.npy; do ln -sf $(pwd -P)/$f $W/$(basename $f); done
for f in $VD/sphfit_c*_k24${TAG}.npy; do ln -sf $f $W/$(basename $f); done
for f in $W/*.npz $W/sphfit_*.npy; do ln -sf ../$(basename $f) $W/F/$(basename $f); done
FT="FT_LOGW=0.3 FT_EPOCHS=16"
BASE="PSKIP=1 BACKBONE=1 BB_COL=postU_pclick UCU=1 JOINT=1 POST_FIT=1 POST_ITEM=1 POST=1 RATES=1 NOCAL=1 OE=1 KAPPA=1 SPH=1 BAG=1 MF=1 FT=1 EV=1 CACHE_X=1 TARGETS=all SPHFIT=1 PIPE_SEED=3 $FT"
export OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8 MKL_NUM_THREADS=8
( /usr/bin/time -v env $BASE SPHFIT_TAG=$TAG K_SVD=24 VAL_DAY=4 CACHE_PRE=v_ N_THREADS=16 DATA_DIR=$W python pipeline.py val > box/logs/box2_r25cache_val.log 2>&1
  cmp -s $S/v_Rtr.npy $W/v_Rtr.npy && cmp -s $S/v_Rva.npy $W/v_Rva.npy && touch $W/VAL_CACHE_DONE || echo "VAL ROWS DIFFER" >> box/logs/box2_r25cache_val.log ) &
( /usr/bin/time -v env $BASE SPHFIT_TAG=$TAG K_SVD=24 N_THREADS=16 DATA_DIR=$W/F PRED_OUT=$W/l1/sf_ev.npy python pipeline.py final > box/logs/box2_r25cache_final.log 2>&1
  for f in $W/F/final_*; do ln -sf F/$(basename $f) $W/$(basename $f); done
  cmp -s $S/final_Rtr.npy $W/final_Rtr.npy && cmp -s $S/final_Rev.npy $W/final_Rev.npy && touch $W/FINAL_CACHE_DONE || echo "FINAL ROWS DIFFER" >> box/logs/box2_r25cache_final.log ) &
wait; echo "DONE val=$([ -f $W/VAL_CACHE_DONE ] && echo ok || echo FAIL) final=$([ -f $W/FINAL_CACHE_DONE ] && echo ok || echo FAIL)" > box/logs/box2_r25cache.done
