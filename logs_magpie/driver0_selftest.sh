#!/usr/bin/env bash
cd "/c/Users/luka/magpie" || exit 1
. tools/loop/mg_ramgate.sh
run selftest_dummy logs_magpie/selftest_dummy.log 0.5 "$PY" -c "print('gate ok')"
run selftest_gate_sf24 logs_magpie/selftest_gate_sf24.log 1.0 FAST=1 "$PY" -u tools/loop/mg_gate.py sf_k24:data/s4sf_k24_pva_bag.npy:data/s4sf_k24_Rva.npy:data/l1/sf_k24_ev.npy
"$PY" tools/loop/passed.py logs_magpie/selftest_gate_sf24.log
echo "$(date +%T) DRIVER0 finished"
