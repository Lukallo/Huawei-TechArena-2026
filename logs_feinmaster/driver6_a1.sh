#!/usr/bin/env bash
# fm-builder: A1 expo_resid val + eval scores (fixed g1/g2)
cd "$(dirname "$(readlink -f "$0")")/.." || exit 1
. tools/loop/fm_ramgate.sh
run a1_va logs_feinmaster/fm_a1_va.log 2.5 "$PY" fm_peak.py "$PY" -u fm_a1_exporesid.py va || exit 1
run a1_ev logs_feinmaster/fm_a1_ev.log 2.5 "$PY" fm_peak.py "$PY" -u fm_a1_exporesid.py ev || exit 1
echo "$(date +%T) DRIVER6 finished"
