#!/usr/bin/env bash
# box5: G6 extra columns (box3_g5_extra.py G6=1) on one of box5's lineage caches, val + final in parallel.
#   nohup bash box/drivers/box5_g6x.sh [LINEAGE=k24] > box/logs/box5_g6x_LINEAGE.log 2>&1 &
# Waits for box/work/LINEAGE/{VAL,FINAL}_CACHE_DONE. Output: k24 -> box/work/box5_g6x_{val,final}.npz (first run's names),
# other lineages -> box/work/LINEAGE/box5_g6x_{val,final}.npz; done markers <npz>.done
set -e; cd "$(dirname "$0")/../.."; . .venv/bin/activate; git fetch -q origin loop-magpie
L=${1:-k24}; D=box/work/$L
if [ "$L" = k24 ]; then O=box/work/box5_g6x; else O=$D/box5_g6x; fi
export OMP_NUM_THREADS=16 OPENBLAS_NUM_THREADS=16 MKL_NUM_THREADS=16
run() { M=$1; MK=$2; [ -f ${O}_$M.npz.done ] && return
  until [ -f $D/$MK ]; do sleep 60; done
  python box/drivers/box5_rss.py env G6=1 MODE=$M CACHE=$D OUT=${O}_$M.npz python box/box3_g5_extra.py > box/logs/box5_g6x_${L}_$M.log 2>&1
  touch ${O}_$M.npz.done; echo "$L $M done $(date +%T)"; }
run val VAL_CACHE_DONE & a=$!; run final FINAL_CACHE_DONE & b=$!; wait $a; wait $b; echo "=== $L G6 extras done $(date '+%F %T')"
