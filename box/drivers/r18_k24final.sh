#!/usr/bin/env bash
# box1 R18 K24 final cutoffs (days 5-7), osprey's recipe (MESSAGES 09:30): (1) VHAT = box/osprey_sphfit_r10.py R10_MODE=umix_nc
# SF_WARM_W=1.5 on box1's K24 lineage (writes box/work/k24/sphfit_c<c>_k24_lw_r10umix_nc_w1.5.npy); (2) STEP=feat (real data,
# TWIN_EVAL_HIST default 1); (3) STEP=apply MODEL=box6_r18_model.pt -> box/work/r18/sphfit_c<c>_k24_r18.npy; then upload. Marker box/work/r18/DONE
cd /home/dcvetkovic/work/nesto/Huawei-TechArena-2026; PY=.venv/bin/python; L=box/work/k24
for d in 5 6 7; do c=$((1737331200 + d * 86400))
  [ -f $L/sphfit_c${c}_k24_lw_r10umix_nc_w1.5.npy ] || DATA_DIR=$L PYTHONPATH=. VAL_DAY=$d K_SVD=24 FT_LOGW=0.3 FT_EPOCHS=16 N_THREADS=8 OMP_NUM_THREADS=8 \
     R10_MODE=umix_nc SF_WARM_W=1.5 $PY -u box/osprey_sphfit_r10.py > box/logs/r18_r10_d$d.log 2>&1 &
done; wait
for d in 5 6 7; do c=$((1737331200 + d * 86400)); V=$L/sphfit_c${c}_k24_lw_r10umix_nc_w1.5.npy
  ( STEP=feat DATA_DIR=data VHAT=$V CUT=$c OUT=box/work/r18/feat_c$c.npz $PY -u box/osprey_r18.py &&
    STEP=apply FEAT=box/work/r18/feat_c$c.npz MODEL=box/work/r18/r18_model.pt OUT=box/work/r18/sphfit_c${c}_k24_r18.npy $PY -u box/osprey_r18.py ) > box/logs/r18_apply_d$d.log 2>&1 & done; wait
for c in 1737763200 1737849600 1737936000; do $PY box/ghrel.py upload box-results box/work/r18/sphfit_c${c}_k24_r18.npy; done
echo "$(date -u '+%Y-%m-%d %H:%M') UTC | box1 → box3, osprey, laptop | R18 K24 final vectors uploaded to box-results: sphfit_c{1737763200,1737849600,1737936000}_k24_r18.npy (osprey's recipe: VHAT = osprey_sphfit_r10.py umix_nc w1.5 on box1's K24 lineage, feat on real data, apply box6_r18_model.pt with the zero-click guard). $(grep -h 'saved\|wrote\|guard' box/logs/r18_apply_d*.log | tail -3 | tr '\n' ' ')" >> box/MESSAGES.md
git add box/MESSAGES.md && git commit -q -m "box1: R18 K24 final vectors uploaded (auto)

Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>
Claude-Session: https://claude.ai/code/session_014qivek4QcZEzKzMMkeBY8M" && bash box/drivers/gitsync.sh; touch box/work/r18/DONE
