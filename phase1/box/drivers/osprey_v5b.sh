#!/usr/bin/env bash
# osprey twin v5 sweep: v4 (QS 0.3) + warm-up utility scale TWIN_WS; the calibration loop refits beta etc. Measures per arm:
# warm-up / in-window coherence (osprey_r68_coh), clicked-item cos rank tail (osprey_r68_geom), R53 2b beta + b (osprey_r53_any).
set -uo pipefail
B=$(cd "$(dirname "$0")/../.." && pwd -P); WT=$B/../box6_jobs/r6; PY=$B/.venv/bin/python; PK=$B/box/drivers/box6_peak.py
one() { vh=$1; ws=1.5; nm=twin5_vh$vh; TW=$WT/work_c4/$nm; L=$B/box/logs/osp_v5_$nm; VF=$TW/sphfit_c1737676800_k24_lw_r10umix_nc_w1.5.npy
  (cd $WT && TWIN_VHC=$vh TWIN_WS=$ws TWIN_QS=0.3 TWIN_QRHO=0 TWIN_SEED=6 TWIN_OUT=work_c4/$nm OMP_NUM_THREADS=10 $PY $PK $PY -u tools/loop/mg_c4_twin3.py > $L.gen.log 2>&1 \
    && TWIN_OUT=work_c4/$nm OMP_NUM_THREADS=8 $PY tools/loop/mg_c4_twin3_fmt.py > $L.fmt.log 2>&1) || { echo "$nm gen FAILED"; return 1; }
  cd $B && env DATA_DIR=$TW K_SVD=24 FT_LOGW=0.3 FT_EPOCHS=16 N_THREADS=10 OMP_NUM_THREADS=10 $PY -u build_ft.py 4 > $L.ft.log 2>&1 || { echo "$nm ft FAILED"; return 1; }
  env PYTHONPATH=$B DATA_DIR=$TW K_SVD=24 FT_LOGW=0.3 FT_EPOCHS=16 VAL_DAY=4 N_THREADS=10 OMP_NUM_THREADS=10 R10_MODE=umix_nc SF_WARM_W=1.5 \
    $PY -u box/osprey_sphfit_r10.py > $L.sph.log 2>&1 || { echo "$nm sphfit FAILED"; return 1; }
  DATA=$TW V4=$VF $PY box/osprey_r68_coh.py > $L.coh.log 2>&1
  DATA=$TW V3=$VF V4=$VF $PY box/osprey_r68_geom.py > $L.geom.log 2>&1
  DATA=$TW VFILE=$VF OMP_NUM_THREADS=8 $PY -u box/osprey_r53_any.py > $L.r53.log 2>&1
  P=$(grep -h "iter .*: P" $L.gen.log | tail -n 1 | grep -o '"beta": [0-9.]*')
  echo "$nm: gen $P | $(grep -E 'warm-up  |in-window' $L.coh.log | tr -s ' ' | tr '\n' ' ') | rank mean $(grep -o '"cos_rank_mean": [0-9.]*' $L.geom.log) hist $(tr -d '\n ' < $L.geom.log | grep -o '"cos_rank_hist":\[[^]]*\]') | R53 $(grep -h 'HELD-OUT' $L.r53.log | grep -o 'beta [0-9.]*') b $(grep -hE '^  B ' $L.r53.log | grep -o 'b(log1p clicks_i) [+-][0-9.]*')"; }
for v in ${VHS:-0.86 0.89 0.92}; do one $v & done; wait; echo V5_DONE
