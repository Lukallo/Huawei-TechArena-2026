#!/usr/bin/env bash
# fm-executor: F1 centered-linear follow-up + fm_gate of F1-lin and F3 OOF scores
cd "$(dirname "$(readlink -f "$0")")/.." || exit 1
. tools/loop/fm_ramgate.sh
run f1_lin logs_feinmaster/fm_f1_lin.log 2.5 "$PY" fm_peak.py "$PY" -u fm_f1_lin.py || exit 1
run gate_f1lin logs_feinmaster/gate_f1lin.log 1.5 "$PY" -u tools/loop/fm_gate.py f1lin:data/fm_f1_lin_va.npy:data/fm_pool_rva.npy
run gate_f3 logs_feinmaster/gate_f3.log 1.5 "$PY" -u tools/loop/fm_gate.py f3:data/fm_f3_va.npy:data/fm_pool_rva.npy
echo "$(date +%T) DRIVER2 finished"
