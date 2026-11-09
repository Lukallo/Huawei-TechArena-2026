#!/usr/bin/env bash
# osprey R66 step 1: twin v4 = twin v3 + latent item quality q_i ~ N(0, TWIN_QS^2) (Marsellus 14:30: no circular real n_i) (worktree ../box6_jobs/r6, local hook in mg_c4_twin3.py),
# seed 6 as twin v3; chain gen -> fmt -> build_ft -> R10 sphfit (the estimator) -> R53 anatomy step 2b (measured b vs real 0.155).
set -uo pipefail
B=$(cd "$(dirname "$0")/../.." && pwd -P); WT=$B/../box6_jobs/r6; PY=$B/.venv/bin/python; PK=$B/box/drivers/box6_peak.py
one() { qs=$1; nm=twin4_q$qs; TW=$WT/work_c4/$nm; L=$B/box/logs/osp_r66_$nm
  (cd $WT && TWIN_QS=$qs TWIN_QRHO=${QRHO:-0} TWIN_SEED=6 TWIN_OUT=work_c4/$nm OMP_NUM_THREADS=12 $PY $PK $PY -u tools/loop/mg_c4_twin3.py > $L.gen.log 2>&1 \
    && TWIN_OUT=work_c4/$nm OMP_NUM_THREADS=8 $PY tools/loop/mg_c4_twin3_fmt.py > $L.fmt.log 2>&1) || { echo "$nm gen FAILED"; return 1; }
  cd $B && env DATA_DIR=$TW K_SVD=24 FT_LOGW=0.3 FT_EPOCHS=16 N_THREADS=12 OMP_NUM_THREADS=12 $PY -u build_ft.py 4 > $L.ft.log 2>&1 || { echo "$nm ft FAILED"; return 1; }
  env PYTHONPATH=$B DATA_DIR=$TW K_SVD=24 FT_LOGW=0.3 FT_EPOCHS=16 VAL_DAY=4 N_THREADS=12 OMP_NUM_THREADS=12 R10_MODE=umix_nc SF_WARM_W=1.5 \
    $PY -u box/osprey_sphfit_r10.py > $L.sph.log 2>&1 || { echo "$nm sphfit FAILED"; return 1; }
  DATA=$TW VFILE=$TW/sphfit_c1737676800_k24_lw_r10umix_nc_w1.5.npy OMP_NUM_THREADS=8 $PY -u box/osprey_r53_any.py > $L.r53.log 2>&1 || { echo "$nm r53 FAILED"; return 1; }
  echo "$nm: $(grep -h 'mean excess' $L.r53.log | cut -c1-120)"; grep -hE "^  (B |TDB)" $L.r53.log | sed -E 's/\| beta.*b\(log1p clicks_i\)/| b/' ; }
for q in ${QSS:-0.3 0.5 0.8}; do one $q & done; wait; echo R66_TWIN4_DONE
