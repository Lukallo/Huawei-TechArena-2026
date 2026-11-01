#!/usr/bin/env bash
cd /c/Users/luka/magpie
. tools/loop/mg_ramgate.sh
run l1_head_a logs_magpie/l1_head_a.log 3.0 MODE=head INIT=svd K=16 WS=0.1 LAM=3 SW=20 TRDAYS=2,3 NR=400 "$PY" -u mg_l1_sals.py
