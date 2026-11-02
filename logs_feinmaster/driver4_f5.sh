#!/usr/bin/env bash
# fm-executor F5 (numpy proxy) then fm_gate on its OOF
cd "$(dirname "$(readlink -f "$0")")/.." || exit 1
. tools/loop/fm_ramgate.sh
run f5_k4sph logs_feinmaster/fm_f5_k4sph.log 3 "$PY" fm_peak.py "$PY" -u fm_f5_k4sph.py || exit 1
run gate_f5 logs_feinmaster/gate_f5.log 1.5 "$PY" -u tools/loop/fm_gate.py f5:data/fm_f5_va.npy:data/fm_pool_rva.npy
echo "$(date +%T) DRIVER4 finished"
