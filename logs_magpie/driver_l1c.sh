#!/usr/bin/env bash
cd /c/Users/luka/magpie
. tools/loop/mg_ramgate.sh
run l1_headsmoke logs_magpie/l1_headsmoke.log 2.5 MODE=head K=16 SW=2 NR=20 "$PY" -u mg_l1_sals.py
