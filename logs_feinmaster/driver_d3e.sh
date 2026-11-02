#!/usr/bin/env bash
cd "$(dirname "$(readlink -f "$0")")/.."
. tools/loop/fm_ramgate.sh
run d3_perdim docs/LOOP_feinmaster/diag/fm_d3_perdim.out 2 "$PY" -u fm_peak.py "$PY" -u docs/LOOP_feinmaster/diag/fm_d3_perdim.py
