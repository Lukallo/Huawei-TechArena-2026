#!/usr/bin/env bash
# family finals for an item2cols TAG directly off the completed final cache (pipeline.py final's own bag is unused)
set -euo pipefail
cd /home/dcvetkovic/work/perftest/Huawei-TechArena-2026; . .venv/bin/activate
TAG=${TAG:-_r18gb1}; W=box/work/i2c$TAG; NAME=i2c${TAG}_g6; LOG=box/logs/i2c$TAG; mkdir -p $W/l1
for f in $W/F/final_*; do ln -sf F/$(basename $f) $W/$(basename $f); done; printf "K_SVD=24\nSPHFIT_TAG=%s\n" $TAG > $W/final_meta.txt
FEXTRA=box/work/box3/g6x_final.npz MODE=final DIR=$W NAME=$NAME SEEDS=1,2 N_THREADS=64 python box/box3_famx.py > $LOG.famfinal.log 2>&1
echo "$(date -u '+%F %T') UTC finals: $W/l1/fam_${NAME}_ev.npy (rows $W/final_Rev.npy)"
