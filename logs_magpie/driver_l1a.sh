#!/usr/bin/env bash
cd /c/Users/luka/magpie
. tools/loop/mg_ramgate.sh
run l1_smoke logs_magpie/l1_smoke.log 1.5 MODE=raw K=16 SW=2 "$PY" -u mg_l1_sals.py
