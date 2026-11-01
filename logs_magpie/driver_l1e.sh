#!/usr/bin/env bash
cd /c/Users/luka/magpie
. tools/loop/mg_ramgate.sh
for cfg in "16 0.1 3" "16 0.1 10" "16 0.1 30" "16 0.25 10" "32 0.1 10" "32 0.1 30"; do set -- $cfg
  pk=1.5; [ $1 = 32 ] && pk=2.5
  run l1_svd_K$1_W$2_L$3 logs_magpie/l1_svd_K$1_W$2_L$3.log $pk MODE=raw INIT=svd K=$1 WS=$2 LAM=$3 SW=20 "$PY" -u mg_l1_sals.py
done
