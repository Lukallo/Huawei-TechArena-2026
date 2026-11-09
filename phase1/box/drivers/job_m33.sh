#!/usr/bin/env bash
# BOX_JOBS JOB-magpie-33 (B10 eval-item-mix weighted selection), loop-magpie@62e2ea8. Smoke then full. Marker box/work/b10_job/DONE
cd /home/dcvetkovic/work/nesto/Huawei-TechArena-2026; mkdir -p box/work/b10_job
.venv/bin/python -u tools/loop/mg_b10_evalmix.py --smoke --jobs 16 > box/logs/b10_smoke.log 2>&1
grep -q "B10_DONE (SMOKE)" box/logs/b10_smoke.log || { echo SMOKE_FAIL > box/work/b10_job/DONE; exit 1; }
.venv/bin/python -u tools/loop/mg_b10_evalmix.py --jobs 48 > box/logs/b10_evalmix.log 2>&1
echo $? > box/work/b10_job/DONE
