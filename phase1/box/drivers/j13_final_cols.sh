#!/usr/bin/env bash
# J13: build box/work/k24/rgcols_final.npz once the submit rg4 frames for cutoffs day 1-3 (end day 7) exist and are quiet.
cd /home/dcvetkovic/work/nesto/Huawei-TechArena-2026; F=/home/dcvetkovic/work/nesto/jobs/adarsh-r7-1/data/rg/repo/data/feat
need="rg4_1737417600_day_1737936000 rg4_1737417600_first_1737936000 rg4_1737504000_day_1737936000 rg4_1737504000_first_1737936000 rg4_1737590400_day_1737936000 rg4_1737590400_first_1737936000"
until ok=1; for n in $need; do f=$F/$n.parquet; { [ -f $f ] && [ $(( $(date +%s) - $(stat -c %Y $f) )) -gt 120 ]; } || ok=0; done; [ $ok = 1 ]; do sleep 60; done
.venv/bin/python box/j13_rgcols.py final box/work/k24 > box/logs/j13_rgcols_final.log 2>&1 && echo done
