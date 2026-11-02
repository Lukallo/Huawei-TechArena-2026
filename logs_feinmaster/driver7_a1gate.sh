#!/usr/bin/env bash
# fm-builder: A1 expo_resid gate
cd "$(dirname "$(readlink -f "$0")")/.." || exit 1
. tools/loop/fm_ramgate.sh
run gate_exporesid logs_feinmaster/gate_exporesid.log 1.5 "$PY" fm_peak.py "$PY" -u tools/loop/fm_gate.py exporesid:data/fm_exporesid_va.npy:data/fm_pool_rva.npy:data/fm_exporesid_ev.npy || exit 1
echo "$(date +%T) DRIVER7 finished"
