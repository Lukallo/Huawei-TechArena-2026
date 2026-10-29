#!/usr/bin/env bash
# SLATE=1 families (co-show slate features on top of the full recipe). Gate, K24 single LGB VAL_DAY=4:
# 0.81255 -> 0.81284, +0.00027 [+0.00003, +0.00050]. Per K: final GBDT bag + 2 MNL seeds, then VAL_DAY=4 MNL on the
# gate's cache (K24) or a fresh VAL_DAY=4 run (others). Resumable; waits for run_slate_gate.sh.
while ps -ef | grep -q "[r]un_slate_gate.sh"; do sleep 60; done
BASE="PSKIP=1 BACKBONE=1 BB_COL=postU_pclick UCU=1 JOINT=1 POST_FIT=1 POST_ITEM=1 POST=1 RATES=1 NOCAL=1 OE=1 KAPPA=1 SPH=1 BAG=1 MF=1 FT=1 EV=1 CACHE_X=1 TARGETS=all SPHFIT=1 PIPE_SEED=3 FT_LOGW=0.3 FT_EPOCHS=16 N_THREADS=12 SLATE=1"
for k in ${KS:-24 20}; do
  echo "=== sl k$k final $(date +%H:%M)"
  if [ ! -f submission_sl_k$k.csv ]; then
    env $BASE K_SVD=$k PRED_OUT=data/l1/sl_k${k}_ev.npy python pipeline.py final > logs_sl_k${k}_final.txt 2>&1
    cp submission.csv submission_sl_k$k.csv
  fi
  for s in 0 1; do
    [ -f data/mnlsl_k${k}_ev_seed$s.npy ] || LOSS=mnl SEED=$s TAG=mnlsl_k$k N_THREADS=12 python slatenet.py final > /dev/null 2>&1
  done
  pre=s4sl_k${k}_
  [ -f data/${pre}pva_bag.npy ] || env $BASE K_SVD=$k VAL_DAY=4 CACHE_PRE=$pre python pipeline.py val > logs_sl_k${k}_val.txt 2>&1
  [ -f data/${pre}mnlsl_va_seed0.npy ] || LOSS=mnl SEED=0 TAG=mnlsl CACHE_PRE=$pre N_THREADS=12 python slatenet.py val > /dev/null 2>&1
  echo "  done k$k $(date +%H:%M)"
done
echo SL_DONE $(date +%H:%M)
