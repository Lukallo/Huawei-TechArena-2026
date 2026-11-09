#!/usr/bin/env bash
# box1: magpie R30 (R25 robustness grid) at day 3 and day 4 on box1's K24 lineage. R18g c3/c4 = existing _r18gb1 (same R10 recipe + r18_model.pt).
cd "$(dirname "$0")/../.."; . .venv/bin/activate; R=box/work/r25; G=box/work/r18
(DATA_DIR=box/work/k24 PYTHONPATH=. VAL_DAY=3 K_SVD=24 FT_LOGW=0.3 FT_EPOCHS=16 N_THREADS=16 OMP_NUM_THREADS=16 R10_MODE=umix_nc SF_WARM_W=1.5 \
  R22_SKW=1 OUT_DIR=box/work/r30 python -u box/magpie_r22_sphfit.py > box/logs/r30_skw_c3.log 2>&1) &
R18G=$G/sphfit_c1737676800_k24_r18gb1.npy SALS=$R/sals16_c1737676800.npy L1PQ=$R/l1pq_c1737676800.npy \
  SKW=box/work/r22/sphfit_c1737676800_k24_r10umix_nc_w1.5_cu0_own_wb0_nd1_r22o0s1.npy python tools/loop/mg_r30_grid.py > box/logs/r30_c4.log 2>&1
wait
SK3=$(ls box/work/r30/sphfit_c1737590400_*.npy | head -1)
CUT=1737590400 R18G=$G/sphfit_c1737590400_k24_r18gb1.npy SALS=$R/sals16_c1737590400.npy L1PQ=$R/l1pq_c1737590400.npy SKW=$SK3 \
  python tools/loop/mg_r30_grid.py > box/logs/r30_c3.log 2>&1
touch box/work/r30/DONE
