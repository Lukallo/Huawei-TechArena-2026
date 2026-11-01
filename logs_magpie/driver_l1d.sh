#!/usr/bin/env bash
cd /c/Users/luka/magpie
. tools/loop/mg_ramgate.sh
for WS in 0.1 0.25; do for L in 10 30; do
  run l1_grid_K16_W${WS}_L${L} logs_magpie/l1_grid_K16_W${WS}_L${L}.log 1.5 MODE=raw K=16 WS=$WS LAM=$L SW=20 "$PY" -u mg_l1_sals.py
done; done
run l1_grid_K16_W0.1_L3_B1 logs_magpie/l1_grid_K16_W0.1_L3_B1.log 1.5 MODE=raw K=16 WS=0.1 LAM=3 BIAS=1 SW=20 "$PY" -u mg_l1_sals.py
