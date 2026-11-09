#!/usr/bin/env bash
# box3 learning-curve pre-test: waits for the K24 val cache, then family.py arms at 100% / 50% / 25% of training events.
set -e; cd "$(dirname "$0")/../.."; . .venv/bin/activate
until [ -f box/work/k24/VAL_CACHE_DONE ]; do sleep 60; done
echo "val cache ready $(date '+%F %T')"
run() { ROWSEL=sub$1 MODE=val DIR=box/work/k24 NAME=box3_lc$2 SEEDS=1 N_THREADS=$3 /usr/bin/time -v python box/box3_lcurve.py > box/logs/box3_lc$2.log 2>&1; }
run 1.0 100 64
run 0.5 050 44 & run 0.25 025 44 & wait
for f in 100 050 025; do echo "== $f"; grep -E "training rows|AUC at|VAL |Maximum resident" box/logs/box3_lc$f.log; done
touch box/work/box3/LCURVE_DONE
