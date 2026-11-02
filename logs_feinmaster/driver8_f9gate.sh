#!/usr/bin/env bash
# fm-executor F9: the one fm_gate run of the discoverer's OOF (A1 + recency term)
cd "$(dirname "$(readlink -f "$0")")/.." || exit 1
. tools/loop/fm_ramgate.sh
run gate_d3rec logs_feinmaster/gate_d3rec.log 1.5 "$PY" fm_peak.py "$PY" -u tools/loop/fm_gate.py d3rec:data/fm_d3_geom2_best_va.npy:data/fm_pool_rva.npy
echo "$(date +%T) DRIVER8 finished"
