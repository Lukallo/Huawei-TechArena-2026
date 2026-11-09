#!/usr/bin/env bash
# osprey R18 twin side: the same estimation chain as real K24 (fam2.sh FT recipe + R10 w1.5 sphfit) on magpie's twin v3, then R18 features.
set -euo pipefail
cd "$(dirname "$0")/../.."; . .venv/bin/activate; TW=/home/dcvetkovic/work/perftest/box6_jobs/r6/work_c4/twin3
env DATA_DIR=$TW K_SVD=24 FT_LOGW=0.3 FT_EPOCHS=16 N_THREADS=24 OMP_NUM_THREADS=24 python box/drivers/box6_peak.py python -u build_ft.py 4 > box/logs/osp_r18_tw_ft.log 2>&1
env PYTHONPATH=$PWD DATA_DIR=$TW K_SVD=24 FT_LOGW=0.3 FT_EPOCHS=16 VAL_DAY=4 N_THREADS=24 OMP_NUM_THREADS=24 R10_MODE=umix_nc SF_WARM_W=1.5   python box/drivers/box6_peak.py python -u box/osprey_sphfit_r10.py > box/logs/osp_r18_tw_sph.log 2>&1
STEP=feat DATA_DIR=$TW VHAT=$TW/sphfit_c1737676800_k24_lw_r10umix_nc_w1.5.npy CUT=1737676800 TWIN_EVAL_HIST=0 OUT=box/work/osp_r18/twin_feat_c4.npz   python -u box/osprey_r18.py > box/logs/osp_r18_tw_feat.log 2>&1
STEP=train FEAT=box/work/osp_r18/twin_feat_c4.npz TRUTH=$TW/truth.npz OUT=box/work/osp_r18/mixer.pt NT=32 python -u box/osprey_r18.py > box/logs/osp_r18_train.log 2>&1
echo R18_TWIN_DONE
