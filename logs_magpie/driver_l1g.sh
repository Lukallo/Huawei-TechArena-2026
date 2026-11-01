#!/usr/bin/env bash
cd /c/Users/luka/magpie
. tools/loop/mg_ramgate.sh
run gate_L1 logs_magpie/gate_L1.log 1.0 "$PY" -u tools/loop/mg_gate.py L1:data/mg_l1_va.npy:data/mg_l1_Rva.npy
