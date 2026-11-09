#!/usr/bin/env bash
# box1 SINGLE inputs: C1 fit, then cuts 2-7 (projection), then rows for v_ / final_ / d6_.
set -e; cd "$(dirname "$0")/../.."; P=.venv/bin/python; L=box/logs/single
env OMP_NUM_THREADS=32 OPENBLAS_NUM_THREADS=32 $P box/single/single_seggrp.py cut 1 > $L/cut1.log 2>&1
pids=""; for d in 2 3 4 5 6 7; do env OMP_NUM_THREADS=12 OPENBLAS_NUM_THREADS=12 $P box/single/single_seggrp.py cut $d > $L/cut$d.log 2>&1 & pids="$pids $!"; done
for p in $pids; do wait $p; done
pids=""; for pre in v_ final_ d6_; do $P box/single/single_seggrp.py rows $pre > $L/rows_$pre.log 2>&1 & pids="$pids $!"; done
for p in $pids; do wait $p; done
echo SEGGRP_DONE
