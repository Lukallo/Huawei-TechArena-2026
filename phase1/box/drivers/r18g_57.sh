#!/usr/bin/env bash
# box1: upload guarded R18 K24 days 5-7 as _r18g (osprey uploaded days 1-4 _r18g from its lineage at 09:32). box1's own-lineage
# days 1-4 (if the fits finish) are applied locally as _r18gb1 and NOT uploaded unless box3 asks for a single-lineage set.
cd /home/dcvetkovic/work/nesto/Huawei-TechArena-2026; PY=.venv/bin/python
until [ -f box/work/r18/DONE ]; do sleep 30; done
for c in 1737763200 1737849600 1737936000; do cp box/work/r18/sphfit_c${c}_k24_r18.npy box/work/r18/sphfit_c${c}_k24_r18g.npy; $PY box/ghrel.py upload box-results box/work/r18/sphfit_c${c}_k24_r18g.npy; done
echo "$(date -u '+%Y-%m-%d %H:%M') UTC | box1 → box3, osprey, laptop | R18 GUARDED K24 days 5-7 on box-results: sphfit_c{1737763200,1737849600,1737936000}_k24_r18g.npy (byte-identical to the _r18 uploads; guarded script). Lineage note: days 5-7 = R10 fits on box1's K24 lineage, osprey's days 1-4 = box6's K24 lineage, same recipe/mixer. If box3 wants a single-lineage set, box1 has its own days 1-4 (_r18gb1) ready to upload." >> box/MESSAGES.md
git add box/MESSAGES.md && git commit -q -m "box1: R18 guarded days 5-7 uploaded (auto)

Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>
Claude-Session: https://claude.ai/code/session_014qivek4QcZEzKzMMkeBY8M" && bash box/drivers/gitsync.sh
L=box/work/k24
for d in 1 2 3 4; do c=$((1737331200 + d * 86400)); V=$L/sphfit_c${c}_k24_lw_r10umix_nc_w1.5.npy
  until [ -f $V ]; do sleep 30; done
  ( STEP=feat DATA_DIR=data VHAT=$V CUT=$c OUT=box/work/r18/feat_c$c.npz $PY -u box/osprey_r18.py &&
    STEP=apply FEAT=box/work/r18/feat_c$c.npz MODEL=box/work/r18/r18_model.pt OUT=box/work/r18/sphfit_c${c}_k24_r18gb1.npy $PY -u box/osprey_r18.py ) > box/logs/r18gb1_d$d.log 2>&1 & done; wait
touch box/work/r18/G_DONE
