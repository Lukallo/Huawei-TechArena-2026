#!/usr/bin/env bash
# box5: G6 extra columns (box3_g5_extra.py G6=1) on box5's K24 cache, val + final in parallel.
#   nohup bash box/drivers/box5_g6x.sh > box/logs/box5_g6x.log 2>&1 &   -> box/work/box5_g6x_{val,final}.npz, markers .done
set -e; cd "$(dirname "$0")/../.."; . .venv/bin/activate; git fetch -q origin loop-magpie
export OMP_NUM_THREADS=16 OPENBLAS_NUM_THREADS=16 MKL_NUM_THREADS=16
run() { [ -f box/work/box5_g6x_$1.npz.done ] && return
  python box/drivers/box5_rss.py env G6=1 MODE=$1 CACHE=box/work/k24 OUT=box/work/box5_g6x_$1.npz python box/box3_g5_extra.py > box/logs/box5_g6x_$1.log 2>&1
  touch box/work/box5_g6x_$1.npz.done; echo "$1 done $(date +%T)"; }
run val & a=$!; run final & b=$!; wait $a; wait $b; echo "=== G6 extras done $(date '+%F %T')"
