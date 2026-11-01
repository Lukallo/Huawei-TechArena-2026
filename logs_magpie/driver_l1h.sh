#!/usr/bin/env bash
cd /c/Users/luka/magpie
. tools/loop/mg_ramgate.sh
run l1_head_b logs_magpie/l1_head_b.log 4.0 MODE=head INIT=svd K=16 WS=0.1 LAM=3 SW=20 TRDAYS=1,2,3 NR=600 NSEED=2 OUTN=mg_l1b "$PY" -u mg_l1_sals.py
