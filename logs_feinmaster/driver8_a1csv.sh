#!/usr/bin/env bash
# fm-builder: A1 expo_resid candidate CSV (full-val Caruana on pool + exporesid, as fm_gate --csv)
cd "$(dirname "$(readlink -f "$0")")/.." || exit 1
. tools/loop/fm_ramgate.sh
run csv_exporesid logs_feinmaster/csv_exporesid.log 1.5 "$PY" fm_peak.py "$PY" -u tools/loop/fm_gate.py exporesid:data/fm_exporesid_va.npy:data/fm_pool_rva.npy:data/fm_exporesid_ev.npy --csv submission_feinmaster_exporesid.csv || exit 1
echo "$(date +%T) DRIVER8 finished"
