#!/usr/bin/env bash
# fm-executor F1: history-as-exposure prototype, then fm_gate on the OOF residual scores (A and B)
cd "$(dirname "$(readlink -f "$0")")/.." || exit 1
. tools/loop/fm_ramgate.sh
run f1_histexpo logs_feinmaster/fm_f1_histexpo.log 3 "$PY" fm_peak.py "$PY" -u fm_f1_histexpo.py || exit 1
run gate_f1A logs_feinmaster/gate_f1A.log 1.5 "$PY" -u tools/loop/fm_gate.py f1A:data/fm_f1_A_va.npy:data/fm_pool_rva.npy
run gate_f1B logs_feinmaster/gate_f1B.log 1.5 "$PY" -u tools/loop/fm_gate.py f1B:data/fm_f1_B_va.npy:data/fm_pool_rva.npy
echo "$(date +%T) DRIVER1 finished"
