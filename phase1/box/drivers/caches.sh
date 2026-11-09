#!/usr/bin/env bash
# Feature caches for one K with the sf recipe (leak-free sphfit): a VAL_DAY=4 cache data/s4b{K}_* and a final cache
# in data_f{K}/ (own folder, since final caches are always named final_*). Needs prep.sh done for K, days 1-7.
#   K=24 bash box/drivers/caches.sh        (val and final run in parallel; each peaks ~7-10 GB)
# Extra env passes through (e.g. SVD_ROW=0.5 SVD_COL=0.5 DATA_DIR=data_r05 TAG=r05).
cd "$(git rev-parse --show-toplevel)"; . .venv/bin/activate; mkdir -p box/logs
K=${K:-24}; SRC=${DATA_DIR:-data}; TAG=${TAG:-b}
BASE="PSKIP=1 BACKBONE=1 BB_COL=postU_pclick UCU=1 JOINT=1 POST_FIT=1 POST_ITEM=1 POST=1 RATES=1 NOCAL=1 OE=1 KAPPA=1 SPH=1 BAG=1 MF=1 FT=1 EV=1 CACHE_X=1 CACHE_ONLY=1 TARGETS=all SPHFIT=1 PIPE_SEED=3 FT_LOGW=0.3 FT_EPOCHS=16 N_THREADS=16"
V=s4${TAG}${K}_
[ -f "$SRC/${V}Rva.npy" ] || env $BASE DATA_DIR=$SRC K_SVD=$K VAL_DAY=4 CACHE_PRE=$V python pipeline.py val > box/logs/cache_val_${TAG}$K.log 2>&1 &
FD=data_f${TAG}$K
if [ ! -f "$FD/final_Rev.npy" ]; then
  bash box/mkdata.sh f${TAG}$K "$SRC" > /dev/null
  env $BASE DATA_DIR=$FD K_SVD=$K python pipeline.py final > box/logs/cache_final_${TAG}$K.log 2>&1 &
fi
wait
ls "$SRC/${V}Rva.npy" "$FD/final_Rev.npy" && echo "$(date +%T) CACHES ${TAG}$K finished" || echo "CACHES ${TAG}$K FAILED"
