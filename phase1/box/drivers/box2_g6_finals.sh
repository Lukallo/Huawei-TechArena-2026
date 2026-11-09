#!/usr/bin/env bash
# box2: G6 final block, then J21 final head (l15_l14hg6) and J18+G6 final (box2_j18g6, 850 rounds) in parallel
cd "$(dirname "$0")"; B=/home/dcvetkovic/work/perftest/Huawei-TechArena-2026
[ -f box/work/l15/expoBg6_final.npz ] || /usr/bin/time -v env G6=1 MODE=final CACHE=$B/box/work/k24 MERGE=box/work/l15/expoB_final.npz \
  OUT=box/work/l15/expoBg6_final.npz DATA_DIR=data .venv/bin/python -u $B/box/box3_g5_extra.py > box/logs/box2_g6_final.log 2>&1 || { echo "EXIT g6final" > box/logs/box2_g6_finals.done; exit 1; }
ARM=l15_l14hg6 XF=expoBg6 bash box2_jg_head.sh final & a=$!
NR=850 bash box2_j18_head.sh final box2_j18g6 EXPO_EXTRA=box/work/l15/expoBg6_final.npz & b=$!
wait $a; wait $b; echo "EXIT 0" > box/logs/box2_g6_finals.done
