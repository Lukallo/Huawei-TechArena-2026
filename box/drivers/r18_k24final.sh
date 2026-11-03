#!/usr/bin/env bash
# box1 R18 pre-stage (laptop 09:28): K24 final cutoffs days 5-7. Step 1: R10 umix_nc w1.5 sphfit (BOOT=0 = the plain R10 fit) per
# cutoff on box1's K24 lineage. Step 2/3 (osprey_r18.py feat + apply) run once osprey's twin model.pt is at box/work/r18/r18_model.pt.
cd /home/dcvetkovic/work/nesto/Huawei-TechArena-2026; PY=.venv/bin/python
export DATA_DIR=box/work/k24 PYTHONPATH=. K_SVD=24 FT_LOGW=0.3 FT_EPOCHS=16 N_THREADS=8 R10_MODE=umix_nc SF_WARM_W=1.5 BOOT=0 OMP_NUM_THREADS=8
for d in 5 6 7; do mkdir -p box/work/r18/d$d; VAL_DAY=$d OUT_DIR=box/work/r18/d$d $PY -u box/magpie_r16_sphfit.py > box/logs/r18_r10_d$d.log 2>&1 & done; wait
ls box/work/r18/d*/
until [ -f box/work/r18/r18_model.pt ]; do sleep 60; done
unset DATA_DIR
for d in 5 6 7; do c=$((1737331200 + d * 86400)); V=$(ls box/work/r18/d$d/*.npy | head -1)
  ( STEP=feat DATA_DIR=data VHAT=$V CUT=$c OUT=box/work/r18/feat_c$c.npz $PY -u box/osprey_r18.py &&
    STEP=apply FEAT=box/work/r18/feat_c$c.npz MODEL=box/work/r18/r18_model.pt OUT=box/work/r18/sphfit_c${c}_k24_r18.npy $PY -u box/osprey_r18.py ) > box/logs/r18_apply_d$d.log 2>&1 & done; wait
ls -la box/work/r18/sphfit_c*_k24_r18.npy; touch box/work/r18/DONE
