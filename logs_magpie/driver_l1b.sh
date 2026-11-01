#!/usr/bin/env bash
cd /c/Users/luka/magpie
. tools/loop/mg_ramgate.sh
for K in 16 32; do for WS in 0.1 0.25; do for L in 1 3; do
  pk=1.5; [ $K = 32 ] && pk=2.5
  run l1_grid_K${K}_W${WS}_L${L} logs_magpie/l1_grid_K${K}_W${WS}_L${L}.log $pk MODE=raw K=$K WS=$WS LAM=$L SW=20 "$PY" -u mg_l1_sals.py
done; done; done
