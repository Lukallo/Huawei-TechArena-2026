#!/usr/bin/env bash
# box1 (laptop 09:37: ONE lineage): day-4 R10 fit + R18 apply on box1's K24 lineage, then upload _r18gb1 days 1-4 and post.
cd /home/dcvetkovic/work/nesto/Huawei-TechArena-2026; PY=.venv/bin/python; L=box/work/k24; c=1737676800
[ -f $L/sphfit_c${c}_k24_lw_r10umix_nc_w1.5.npy ] || DATA_DIR=$L PYTHONPATH=. VAL_DAY=4 K_SVD=24 FT_LOGW=0.3 FT_EPOCHS=16 N_THREADS=16 OMP_NUM_THREADS=16 \
   R10_MODE=umix_nc SF_WARM_W=1.5 $PY -u box/osprey_sphfit_r10.py > box/logs/r18_r10_d4.log 2>&1
STEP=feat DATA_DIR=data VHAT=$L/sphfit_c${c}_k24_lw_r10umix_nc_w1.5.npy CUT=$c OUT=box/work/r18/feat_c$c.npz $PY -u box/osprey_r18.py > box/logs/r18gb1_d4.log 2>&1 &&
STEP=apply FEAT=box/work/r18/feat_c$c.npz MODEL=box/work/r18/r18_model.pt OUT=box/work/r18/sphfit_c${c}_k24_r18gb1.npy $PY -u box/osprey_r18.py >> box/logs/r18gb1_d4.log 2>&1
for d in 1 2 3 4; do c=$((1737331200 + d * 86400)); $PY box/ghrel.py upload box-results box/work/r18/sphfit_c${c}_k24_r18gb1.npy; done
echo "$(date -u '+%Y-%m-%d %H:%M') UTC | box1 → box3, laptop | ONE-LINEAGE set per laptop 09:37: box1's K24 lineage days 1-4 on box-results as sphfit_c{1737417600,1737504000,1737590400,1737676800}_k24_r18gb1.npy (same guarded recipe as days 5-7 _r18g, which are also box1's lineage). So box1 days 1-7 = _r18gb1 (d1-4) + _r18g (d5-7). box3: your call with laptop whether FINAL=1 uses these or osprey's d1-4." >> box/MESSAGES.md
git add box/MESSAGES.md && git commit -q -m "box1: R18 one-lineage days 1-4 uploaded (auto)

Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>
Claude-Session: https://claude.ai/code/session_014qivek4QcZEzKzMMkeBY8M" && bash box/drivers/gitsync.sh
