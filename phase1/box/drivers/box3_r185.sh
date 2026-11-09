#!/usr/bin/env bash
# R185 arm B (angel 17:18 / 17:21, Marsellus 17:21: hosted on box3): ICTR_EB=1 (empirical-Bayes item-CTR prior, loop-angel@951d648
# pipeline.py, kept as ./pipeline_eb.py verbatim; the shared pipeline.py is untouched) on box3's i2c_r18gb1 lineage, true-swap target
# box3_i2c_r18gb1_g6s4. ARM = patched caches (v_ / d6_ / final) in box/work/i2c_r18gb1eb; CONTROL = the unpatched lineage box/work/i2c_r18gb1
# (existing v_ / final_ caches, new d6_ cache). Family = box3_famx.py, G6 FEXTRA on each cache's rows, SEEDS 1-4, n* fixed from the shipped
# member's C4 json (fam_i2c_r18gb1_g6s4_nstar.json {0: 440, 1: 570}); final at n* x 1.42 (family.py). Outputs named angel_i2ceb / angel_i2cctl.
set -uo pipefail; cd "$(dirname "$0")/../.."; . .venv/bin/activate
W=box/work/i2c_r18gb1; A=box/work/i2c_r18gb1eb; L=box/logs/r185; mkdir -p $A $A/F $A/l1 $W/l1
NS=$W/fam_i2c_r18gb1_g6s4_nstar.json; D6R=box/work/combo13/box5_d6_rows.npy; [ -f $D6R ] || D6R=box/work/r170/box5_d6_rows.npy
FT="FT_LOGW=0.3 FT_EPOCHS=16"
BASE="PSKIP=1 BACKBONE=1 BB_COL=postU_pclick UCU=1 JOINT=1 POST_FIT=1 POST_ITEM=1 POST=1 RATES=1 NOCAL=1 OE=1 KAPPA=1 SPH=1 BAG=1 MF=1 FT=1 EV=1 CACHE_X=1 TARGETS=all SPHFIT=1 PIPE_SEED=3 $FT"
say() { echo "$(date -u '+%F %T') UTC $*"; }
for f in $W/train.npz $W/eval.npz $W/meta.npz $W/ft_c*_k24_*.npz $W/sphfit_c*_k24_*.npy; do ln -sf $(readlink -f $f) $A/$(basename $f); ln -sf $(readlink -f $f) $A/F/$(basename $f); done
export OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8 MKL_NUM_THREADS=8
# ---- stage 1: caches (parallel)
( env $BASE ICTR_EB=1 CACHE_ONLY=1 SPHFIT_TAG=_r18gb1 K_SVD=24 VAL_DAY=4 CACHE_PRE=v_  N_THREADS=20 DATA_DIR=$A python pipeline_eb.py val > $L.arm_v.log 2>&1 && touch $A/V_DONE; say arm v_ done ) &
( env $BASE ICTR_EB=1 CACHE_ONLY=1 SPHFIT_TAG=_r18gb1 K_SVD=24 VAL_DAY=6 CACHE_PRE=d6_ N_THREADS=20 DATA_DIR=$A python pipeline_eb.py val > $L.arm_d6.log 2>&1 && touch $A/D6_DONE; say arm d6_ done ) &
( env $BASE ICTR_EB=1 SPHFIT_TAG=_r18gb1 K_SVD=24 N_THREADS=20 DATA_DIR=$A/F PRED_OUT=$A/l1/sf_ev.npy python pipeline_eb.py final > $L.arm_final.log 2>&1 \
    && for f in $A/F/final_*; do ln -sf F/$(basename $f) $A/$(basename $f); done && printf "K_SVD=24\nSPHFIT_TAG=_r18gb1\n" > $A/final_meta.txt && touch $A/FINAL_DONE; say arm final done ) &
( env $BASE CACHE_ONLY=1 SPHFIT_TAG=_r18gb1 K_SVD=24 VAL_DAY=6 CACHE_PRE=d6_ N_THREADS=20 DATA_DIR=$W python pipeline.py val > $L.ctl_d6.log 2>&1 && touch $W/D6_DONE; say ctl d6_ done ) &
# control va / ev families need no new cache: start now
( FEXTRA=box/work/box3/g6x_val.npz MODE=val DIR=$W NAME=angel_i2cctl SEEDS=1,2,3,4 NSTAR_FROM=$NS N_THREADS=12 python -u box/box3_famx.py > $L.ctl_fam_va.log 2>&1; say ctl va family done ) &
( FEXTRA=box/work/box3/g6x_final.npz MODE=final DIR=$W NAME=angel_i2cctl SEEDS=1,2,3,4 NSTAR_FROM=$NS N_THREADS=12 python -u box/box3_famx.py > $L.ctl_fam_ev.log 2>&1; say ctl ev family done ) &
wait
for f in $A/V_DONE $A/D6_DONE $A/FINAL_DONE $W/D6_DONE; do [ -f $f ] || { say "MISSING $f (cache failed, see $L.*.log)"; exit 1; }; done
cmp -s $W/v_Rva.npy $A/v_Rva.npy && cmp -s $W/v_Rtr.npy $A/v_Rtr.npy && cmp -s $W/d6_Rva.npy $A/d6_Rva.npy && cmp -s $W/final_Rev.npy $A/final_Rev.npy || { say "arm cache rows != control rows"; exit 1; }
say "caches done; rows arm == control"
# ---- stage 2: G6 extras at C6 (rows only, shared by arm and control: asserted by box3_famx)
MODE=val CACHE=$W PRE=d6_ VAL_DAY=6 G6=1 OUT=$W/g6x_d6.npz python -u box/box3_g5_extra.py > $L.g6x_d6.log 2>&1 || { say G6X_FAIL; exit 1; }
# ---- stage 3: families (arm va / d6 / ev, control d6)
( FEXTRA=box/work/box3/g6x_val.npz MODE=val DIR=$A NAME=angel_i2ceb SEEDS=1,2,3,4 NSTAR_FROM=$NS N_THREADS=24 python -u box/box3_famx.py > $L.arm_fam_va.log 2>&1; say arm va family done ) &
( FEXTRA=$W/g6x_d6.npz MODE=val DIR=$A NAME=angel_i2ceb_d6 PRE=d6_ VAL_CDAY=6 D6ROWS=$D6R SEEDS=1,2,3,4 NSTAR_FROM=$NS N_THREADS=24 python -u box/box3_famx.py > $L.arm_fam_d6.log 2>&1; say arm d6 family done ) &
( FEXTRA=box/work/box3/g6x_final.npz MODE=final DIR=$A NAME=angel_i2ceb SEEDS=1,2,3,4 NSTAR_FROM=$NS N_THREADS=24 python -u box/box3_famx.py > $L.arm_fam_ev.log 2>&1; say arm ev family done ) &
( FEXTRA=$W/g6x_d6.npz MODE=val DIR=$W NAME=angel_i2cctl_d6 PRE=d6_ VAL_CDAY=6 D6ROWS=$D6R SEEDS=1,2,3,4 NSTAR_FROM=$NS N_THREADS=24 python -u box/box3_famx.py > $L.ctl_fam_d6.log 2>&1; say ctl d6 family done ) &
wait; say "R185 ALL DONE"
