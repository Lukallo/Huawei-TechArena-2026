#!/usr/bin/env bash
# osprey R66 step 2: R18 mixer retrained on twin v4 (s 0.3): seeds 6 (= twin4_q0.3), 7, 8 (same truth + q, new noise), pooled as R27;
# applied to real C4 features (real_feat_c4.npz, the R18g inputs) -> R18v4 vectors -> R6 NLL / within (osprey_r26.py eval) vs R18g, R25.
set -uo pipefail
B=$(cd "$(dirname "$0")/../.." && pwd -P); WT=$B/../box6_jobs/r6; PY=$B/.venv/bin/python; PK=$B/box/drivers/box6_peak.py; M=$B/box/work/osp_r18
chain() { s=$1; nm=twin4_q0.3_s$s; [ $s = 6 ] && nm=twin4_q0.3; TW=$WT/work_c4/$nm; L=$B/box/logs/osp_r66_$nm
  if [ ! -f $TW/sphfit_c1737676800_k24_lw_r10umix_nc_w1.5.npy ]; then
    (cd $WT && TWIN_QS=0.3 TWIN_QRHO=0 TWIN_SEED=$s TWIN_OUT=work_c4/$nm OMP_NUM_THREADS=12 $PY $PK $PY -u tools/loop/mg_c4_twin3.py > $L.gen.log 2>&1 \
      && TWIN_OUT=work_c4/$nm OMP_NUM_THREADS=8 $PY tools/loop/mg_c4_twin3_fmt.py > $L.fmt.log 2>&1) || { echo "$nm gen FAILED"; return 1; }
    cd $B && env DATA_DIR=$TW K_SVD=24 FT_LOGW=0.3 FT_EPOCHS=16 N_THREADS=12 OMP_NUM_THREADS=12 $PY -u build_ft.py 4 > $L.ft.log 2>&1 || { echo "$nm ft FAILED"; return 1; }
    env PYTHONPATH=$B DATA_DIR=$TW K_SVD=24 FT_LOGW=0.3 FT_EPOCHS=16 VAL_DAY=4 N_THREADS=12 OMP_NUM_THREADS=12 R10_MODE=umix_nc SF_WARM_W=1.5 \
      $PY -u box/osprey_sphfit_r10.py > $L.sph.log 2>&1 || { echo "$nm sphfit FAILED"; return 1; }
  fi
  cd $B && STEP=feat DATA_DIR=$TW VHAT=$TW/sphfit_c1737676800_k24_lw_r10umix_nc_w1.5.npy CUT=1737676800 TWIN_EVAL_HIST=0 OUT=$M/twin4_feat_s${s}_c4.npz \
    $PY -u box/osprey_r18.py > $L.feat.log 2>&1 || { echo "$nm feat FAILED"; return 1; }
  echo "$nm ready: $(grep -h 'Vhat cos' $L.gen.log 2>/dev/null) $(grep -h 'best dev' $L.sph.log | cut -c1-60)"; }
chain 6 & chain 7 & chain 8 & wait
for s in 6 7 8; do [ -f $M/twin4_feat_s${s}_c4.npz ] || { echo "missing feat s$s"; exit 1; }; done
TR=$WT/work_c4/twin4_q0.3/truth.npz,$WT/work_c4/twin4_q0.3_s7/truth.npz,$WT/work_c4/twin4_q0.3_s8/truth.npz
STEP=train FEAT=$M/twin4_feat_s6_c4.npz,$M/twin4_feat_s7_c4.npz,$M/twin4_feat_s8_c4.npz TRUTH=$TR OUT=$M/mixer_v4.pt NT=32 $PY -u box/osprey_r18.py > $B/box/logs/osp_r66_train.log 2>&1
grep -hE "CV cos|items with" $B/box/logs/osp_r66_train.log
STEP=apply FEAT=$M/real_feat_c4.npz MODEL=$M/mixer_v4.pt OUT=$B/box/work/k24/sphfit_c1737676800_k24_r18v4.npy $PY -u box/osprey_r18.py > $B/box/logs/osp_r66_apply.log 2>&1; tail -n 2 $B/box/logs/osp_r66_apply.log
for v in r18g r18v4 r25g; do echo "== $v"; STEP=eval DATA_DIR=data VF=box/work/k24/sphfit_c1737676800_k24_$v.npy $PY -u box/osprey_r26.py 2>&1 | tail -n 2; done
echo R66_R18_DONE
