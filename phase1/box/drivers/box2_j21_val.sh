#!/usr/bin/env bash
# box2 J21 val: G6 extra block (merged with L28 expoB_val), then arm l15_l14hg6 head
cd "$(dirname "$0")"; B=/home/dcvetkovic/work/perftest/Huawei-TechArena-2026
[ -f box/work/l15/expoBg6_val.npz ] || /usr/bin/time -v env G6=1 MODE=val CACHE=$B/box/work/k24 PRE=v_ MERGE=box/work/l15/expoB_val.npz \
  OUT=box/work/l15/expoBg6_val.npz DATA_DIR=data .venv/bin/python -u $B/box/box3_g5_extra.py > box/logs/box2_g6_val.log 2>&1 || { echo "EXIT g6" > box/logs/box2_l15_l14hg6_val.done; exit 1; }
ARM=l15_l14hg6 XF=expoBg6 bash box2_jg_head.sh val
