#!/usr/bin/env bash
# box2 J20 final: G5 final block (merged with L28 expoB_final), then the l15_l14hg final head
cd "$(dirname "$0")"; B=/home/dcvetkovic/work/perftest/Huawei-TechArena-2026
[ -f box/work/l15/expoBg5_final.npz ] || /usr/bin/time -v env MODE=final CACHE=$B/box/work/k24 MERGE=box/work/l15/expoB_final.npz \
  OUT=box/work/l15/expoBg5_final.npz DATA_DIR=data .venv/bin/python -u $B/box/box3_g5_extra.py > box/logs/box2_g5_final.log 2>&1 || { echo "EXIT g5" > box/logs/box2_l15_l14hg_final.done; exit 1; }
bash box2_j20_head.sh final
