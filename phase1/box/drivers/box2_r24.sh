#!/usr/bin/env bash
# box2 R24 kitchen-sink combo, val only (ev placeholders; CSVs invalid, never shipped)
cd "$(git rev-parse --show-toplevel)"; export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
for a in A B C; do
  /usr/bin/time -v .venv/bin/python -u box/box2_combo.py --kept-combo box/work/box2_kept_r24$a.json --out /tmp/claude-1640962601/-home-dcvetkovic-work-perftest-Huawei-TechArena-2026/e7cdf50e-16e8-49f7-93c6-f294cbb01222/scratchpad/INVALID_r24$a.csv --nb 16 --jobs 60 > box/logs/box2_r24$a.log 2> box/logs/box2_r24$a.time
  echo "EXIT $?" > box/logs/box2_r24$a.done
done
