#!/usr/bin/env bash
# Level-1 family "mnl" (LOSS=mnl SlateNet, 3 seeds) on the eval-like split and eval, then the first stack evaluation.
# Needs the caches run_l1_gbdt.sh writes (data/s4_* and data/final_*).
set -e
for s in 0 1 2; do
  LOSS=mnl SEED=$s CACHE_PRE=s4_ python slatenet.py val
  LOSS=mnl SEED=$s python slatenet.py final
done
python l2stack.py val stacks/s4_gbdt_mnl.json
