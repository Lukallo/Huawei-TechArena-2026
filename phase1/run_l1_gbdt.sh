#!/usr/bin/env bash
# Level-1 family "gbdt" for l2stack.py: the v22 feature stack + 4-model bag, on the eval-like split and on eval.
# Outputs: data/s4_pva_bag.npy (+ s4_Xva/yva/Rva caches) and data/l1/gbdt_ev.npy (aligned with data/final_Rev.npy).
set -e
FLAGS="PSKIP=1 BACKBONE=1 BB_COL=postU_pclick UCU=1 JOINT=1 POST_FIT=1 POST_ITEM=1 POST=1 RATES=1 NOCAL=1 OE=1 KAPPA=1 K_SVD=14 SPH=1 BAG=1 MF=1 FT=1 EV=1 CACHE_X=1"
env $FLAGS VAL_DAY=4 CACHE_PRE=s4_ python pipeline.py val
cp best_iter.txt best_iter_s4.txt
env $FLAGS PRED_OUT=data/l1/gbdt_ev.npy python pipeline.py final
cp submission.csv submission_l1_gbdt.csv
