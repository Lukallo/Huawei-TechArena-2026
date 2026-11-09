#!/usr/bin/env bash
# BOX_JOBS JOB-magpie-30 (B5 joint nested re-admission), loop-magpie@9912b62. Waits for the best_2nov run (it uses the
# older mg_l31_blendbake.py), installs the job's code, smoke, then full run. Markers box/work/b5_job/{SMOKE_OK,DONE}
cd /home/dcvetkovic/work/nesto/Huawei-TechArena-2026; mkdir -p box/work/b5_job
until [ -f box/work/l31all/DONE ]; do sleep 30; done
for f in mg_l18_kept_honest.py mg_gate_nested.py mg_l31_blendbake.py mg_b5_readmit.py; do cp tools/loop/$f.b5 tools/loop/$f; done
.venv/bin/python -u tools/loop/mg_b5_readmit.py --smoke --jobs 16 > box/logs/b5_smoke.log 2>&1
grep -q "B5_DONE (SMOKE)" box/logs/b5_smoke.log || { echo SMOKE_FAIL > box/work/b5_job/DONE; exit 1; }
touch box/work/b5_job/SMOKE_OK
.venv/bin/python -u tools/loop/mg_b5_readmit.py --jobs 48 > box/logs/b5_readmit.log 2>&1
echo $? > box/work/b5_job/DONE
