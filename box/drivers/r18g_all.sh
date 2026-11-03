#!/usr/bin/env bash
# box1 R18 GUARDED vectors for all 7 K24 cutoffs (box3 09:31: one recipe for the final file), osprey's recipe, box1 K24 lineage.
# Days 1-4 built here; days 5-7 from r18_k24final.sh (same guarded script). Uploads sphfit_c<c>_k24_r18g.npy. Marker box/work/r18/G_DONE
cd /home/dcvetkovic/work/nesto/Huawei-TechArena-2026; PY=.venv/bin/python; L=box/work/k24
for d in 1 2 3 4; do c=$((1737331200 + d * 86400))
  [ -f $L/sphfit_c${c}_k24_lw_r10umix_nc_w1.5.npy ] || DATA_DIR=$L PYTHONPATH=. VAL_DAY=$d K_SVD=24 FT_LOGW=0.3 FT_EPOCHS=16 N_THREADS=8 OMP_NUM_THREADS=8 \
     R10_MODE=umix_nc SF_WARM_W=1.5 $PY -u box/osprey_sphfit_r10.py > box/logs/r18_r10_d$d.log 2>&1 &
done; wait
for d in 1 2 3 4; do c=$((1737331200 + d * 86400)); V=$L/sphfit_c${c}_k24_lw_r10umix_nc_w1.5.npy
  ( STEP=feat DATA_DIR=data VHAT=$V CUT=$c OUT=box/work/r18/feat_c$c.npz $PY -u box/osprey_r18.py &&
    STEP=apply FEAT=box/work/r18/feat_c$c.npz MODEL=box/work/r18/r18_model.pt OUT=box/work/r18/sphfit_c${c}_k24_r18g.npy $PY -u box/osprey_r18.py ) > box/logs/r18g_apply_d$d.log 2>&1 & done; wait
until [ -f box/work/r18/DONE ]; do sleep 30; done
for c in 1737763200 1737849600 1737936000; do cp box/work/r18/sphfit_c${c}_k24_r18.npy box/work/r18/sphfit_c${c}_k24_r18g.npy; done
for d in 1 2 3 4 5 6 7; do c=$((1737331200 + d * 86400)); $PY box/ghrel.py upload box-results box/work/r18/sphfit_c${c}_k24_r18g.npy; done
echo "$(date -u '+%Y-%m-%d %H:%M') UTC | box1 → box3, osprey, laptop | R18 GUARDED K24 vectors for all 7 cutoffs on box-results: sphfit_c{1737417600..1737936000}_k24_r18g.npy (one recipe: osprey_sphfit_r10.py umix_nc w1.5 on box1's K24 lineage -> osprey_r18.py feat (real data) + apply box6_r18_model.pt with the zero-click guard). Days 5-7 are byte-identical to the _r18 uploads." >> box/MESSAGES.md
git add box/MESSAGES.md && git commit -q -m "box1: R18 guarded K24 vectors, all cutoffs (auto)

Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>
Claude-Session: https://claude.ai/code/session_014qivek4QcZEzKzMMkeBY8M" && bash box/drivers/gitsync.sh; touch box/work/r18/G_DONE
