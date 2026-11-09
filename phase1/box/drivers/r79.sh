#!/usr/bin/env bash
# box1 R79: K24 production VAL cache with 12-hour training cutoffs (STEP_H=12; FLOOR_VEC=1 = half-day cutoffs reuse the previous
# midnight's FT / sphfit / MF vectors). Same BASE flags as fam2.sh. Compare v_pva_bag with box/work/k24/v_pva_bag.npy (24-h control).
cd "$(dirname "$0")/../.."; . .venv/bin/activate
W=box/work/k24s12; FT="FT_LOGW=0.3 FT_EPOCHS=16"
BASE="PSKIP=1 BACKBONE=1 BB_COL=postU_pclick UCU=1 JOINT=1 POST_FIT=1 POST_ITEM=1 POST=1 RATES=1 NOCAL=1 OE=1 KAPPA=1 SPH=1 BAG=1 MF=1 FT=1 EV=1 CACHE_X=1 TARGETS=all SPHFIT=1 PIPE_SEED=3 $FT"
export OMP_NUM_THREADS=16 OPENBLAS_NUM_THREADS=16 MKL_NUM_THREADS=16
env $BASE STEP_H=${STEP_H:-12} FLOOR_VEC=1 K_SVD=24 VAL_DAY=4 CACHE_PRE=v_ N_THREADS=32 DATA_DIR=$W python pipeline.py val > $W/val.log 2>&1 && touch $W/VAL_CACHE_DONE
python - <<PY
import numpy as np; from sklearn.metrics import roc_auc_score
for d in ("box/work/k24", "$W"):
    y = np.load(f"{d}/v_yva.npy"); print(d, "rows tr", len(np.load(f"{d}/v_Rtr.npy")), "pva_lgb", round(roc_auc_score(y, np.load(f"{d}/v_pva_lgb.npy")), 5), "pva_bag", round(roc_auc_score(y, np.load(f"{d}/v_pva_bag.npy")), 5))
PY
python box/pretest.py --name box1_r79_s12bag --val $W/v_pva_bag.npy --val-rows $W/v_Rva.npy 2>&1 | grep -E 'alone|^PRETEST'
python box/pretest.py --name box1_r79_ctl24bag --val box/work/k24/v_pva_bag.npy --val-rows box/work/k24/v_Rva.npy 2>&1 | grep -E 'alone|^PRETEST'
