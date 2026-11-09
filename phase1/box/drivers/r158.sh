#!/usr/bin/env bash
cd "$(dirname "$0")/../.."
FEAT=0 SEED=1 .venv/bin/python -u box/box1_r158_k24feat.py > box/logs/r158_f0_s1.log 2>&1 || exit 1
for s in 2 3; do FEAT=0 SEED=$s .venv/bin/python -u box/box1_r158_k24feat.py > box/logs/r158_f0_s$s.log 2>&1 & done
for s in 1 2 3; do FEAT=1 SEED=$s .venv/bin/python -u box/box1_r158_k24feat.py > box/logs/r158_f1_s$s.log 2>&1 & done
wait; echo R158_DONE
