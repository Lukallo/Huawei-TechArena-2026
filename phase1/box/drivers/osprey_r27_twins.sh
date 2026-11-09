#!/usr/bin/env bash
# osprey R27: extra twin v3 seeds (same truth, new simulated noise) through the R18 chain, for a multi-seed item mixer.
set -uo pipefail
B=$(cd "$(dirname "$0")/../.." && pwd -P); WT=$B/../box6_jobs/r6; PY=$B/.venv/bin/python; PK=$B/box/drivers/box6_peak.py
one() { s=$1; TW=$WT/work_c4/twin3_s$s; L=$B/box/logs/osp_r27_s$s
  (cd $WT && TWIN_SEED=$s TWIN_OUT=work_c4/twin3_s$s OMP_NUM_THREADS=16 $PY $PK $PY -u tools/loop/mg_c4_twin3.py > $L.gen.log 2>&1 \
    && TWIN_OUT=work_c4/twin3_s$s OMP_NUM_THREADS=8 $PY tools/loop/mg_c4_twin3_fmt.py > $L.fmt.log 2>&1) || { echo "s$s gen FAILED"; return 1; }
  cd $B && env DATA_DIR=$TW K_SVD=24 FT_LOGW=0.3 FT_EPOCHS=16 N_THREADS=16 OMP_NUM_THREADS=16 $PY -u build_ft.py 4 > $L.ft.log 2>&1 || { echo "s$s ft FAILED"; return 1; }
  env PYTHONPATH=$B DATA_DIR=$TW K_SVD=24 FT_LOGW=0.3 FT_EPOCHS=16 VAL_DAY=4 N_THREADS=16 OMP_NUM_THREADS=16 R10_MODE=umix_nc SF_WARM_W=1.5 \
    $PY -u box/osprey_sphfit_r10.py > $L.sph.log 2>&1 || { echo "s$s sphfit FAILED"; return 1; }
  STEP=feat DATA_DIR=$TW VHAT=$TW/sphfit_c1737676800_k24_lw_r10umix_nc_w1.5.npy CUT=1737676800 TWIN_EVAL_HIST=0 OUT=$B/box/work/osp_r18/twin_feat_s${s}_c4.npz \
    $PY -u box/osprey_r18.py > $L.feat.log 2>&1 || { echo "s$s feat FAILED"; return 1; }
  echo "s$s done: $(grep -h 'Vhat cos' $L.gen.log) | $(grep -h 'best dev' $L.sph.log)"; }
one 7 & one 8 & wait; echo R27_TWINS_DONE
