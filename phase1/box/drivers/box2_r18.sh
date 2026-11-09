#!/usr/bin/env bash
# box2 R18 swap arms (val only; CSVs invalid). usage: KS="p2 p3" bash box/drivers/box2_r18.sh
cd "$(git rev-parse --show-toplevel)"; export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
for a in ${KS}; do
  PICK=bag .venv/bin/python -u box/box2_combo.py --kept-combo box/work/box2_kept_r18$a.json --out /tmp/claude-1640962601/-home-dcvetkovic-work-perftest-Huawei-TechArena-2026/e7cdf50e-16e8-49f7-93c6-f294cbb01222/scratchpad/INVALID_r18$a.csv --nb 16 --jobs 60 > box/logs/box2_r18$a.log 2>&1
  echo "EXIT $?" > box/logs/box2_r18$a.done
done
