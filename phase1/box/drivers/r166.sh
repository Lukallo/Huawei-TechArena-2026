#!/usr/bin/env bash
cd "$(dirname "$0")/../.."
for LV in 63 255; do
  for s in 0 1 2 3 4 5 6 7; do STEP=train LEAVES=$LV SEED=$s NT=12 .venv/bin/python -u box/box1_r166_union.py > box/logs/r166_l${LV}_s$s.log 2>&1 & done; wait
done; echo R166_DONE
