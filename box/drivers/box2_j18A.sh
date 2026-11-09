#!/usr/bin/env bash
# box2 J18 stage A: production + exposure baseline (box/family.py, r6_q28 recipe) on box2's K24 caches, val then final
cd "$(git rev-parse --show-toplevel)"; . .venv/bin/activate
/usr/bin/time -v env MODE=val DIR=box/work/k24 NAME=box2_k24g N_THREADS=24 python -u box/family.py > box/logs/box2_j18A_val.log 2>&1 \
 && /usr/bin/time -v env MODE=final DIR=box/work/k24 NAME=box2_k24g N_THREADS=24 python -u box/family.py > box/logs/box2_j18A_final.log 2>&1
echo "EXIT $?" > box/logs/box2_j18A.done
