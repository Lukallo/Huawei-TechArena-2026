#!/usr/bin/env bash
# box1 R171: the faithful R170 members at origin C6. (1) rgxg6@C6: pool recipe exactly (--days 3: cuts C3/C4/C5 exist at C6), frames from the
# R84d build (asserted); (2) box3_i2c_r18gb1_g6s4@C6: i2c_r18gb1 cache VAL_DAY=6 (vectors d1-4 _r18gb1 + d5-6 _r18g = box1's guarded lineage),
# G6 FEXTRA at C6, box3_famx SEEDS 1-4, n* fixed from C4 {480, 580}, test rows asserted == box5_d6_rows.
H=/home/dcvetkovic/work/nesto/Huawei-TechArena-2026; J8=/home/dcvetkovic/work/nesto/jobs/j8; L=$H/box/logs; S=1737849600; O=$H/box/work/r171; mkdir -p $O
( cd $J8 && for s in 0 1 2 3 4 5 6; do (OMP_NUM_THREADS=6 .venv/bin/python -u r7_rg_lgbx.py --mode val --val-cutoff $S --days 3 --extra rgxg6 --seeds $s --pred-out $O/val_pred_rgxg6c6_s$s.parquet > $L/r171_lgbx_s$s.log 2>&1) & done; wait; echo "$(date -u +%T) RGXG6_C6_DONE" ) &
( cd $H; . .venv/bin/activate; W=box/work/i2c_r18gb1
  FT="FT_LOGW=0.3 FT_EPOCHS=16"; BASE="PSKIP=1 BACKBONE=1 BB_COL=postU_pclick UCU=1 JOINT=1 POST_FIT=1 POST_ITEM=1 POST=1 RATES=1 NOCAL=1 OE=1 KAPPA=1 SPH=1 BAG=1 MF=1 FT=1 EV=1 CACHE_X=1 TARGETS=all SPHFIT=1 PIPE_SEED=3 $FT"
  export OMP_NUM_THREADS=16 OPENBLAS_NUM_THREADS=16 MKL_NUM_THREADS=16
  env $BASE CACHE_ONLY=1 SPHFIT_TAG=_r18gb1 K_SVD=24 VAL_DAY=6 CACHE_PRE=d6_ N_THREADS=32 DATA_DIR=$W python pipeline.py val > $L/r171_i2cr18_cache.log 2>&1 || { echo CACHE_FAIL; exit 1; }
  MODE=val CACHE=$W PRE=d6_ VAL_DAY=6 G6=1 OUT=$W/g6x_d6.npz python -u box/box3_g5_extra.py > $L/r171_i2cr18_g6x.log 2>&1 || { echo G6X_FAIL; exit 1; }
  FEXTRA=$W/g6x_d6.npz MODE=val DIR=$W NAME=box3_i2c_r18gb1_g6s4_d6 PRE=d6_ VAL_CDAY=6 D6ROWS=box/work/combo13/box5_d6_rows.npy SEEDS=1,2,3,4 NSTAR_FROM=$W/c4_nstar_from_box3.json N_THREADS=48 \
    python -u box/box3_famx.py > $L/r171_i2cr18_fam.log 2>&1 || { echo FAM_FAIL; exit 1; }
  echo "$(date -u +%T) I2CR18_D6_DONE" ) &
wait; echo "$(date -u +%T) R171_BOX1_DONE"
