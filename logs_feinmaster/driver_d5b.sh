#!/usr/bin/env bash
cd "$(dirname "$(readlink -f "$0")")/.."
. tools/loop/fm_ramgate.sh
run d5_within docs/LOOP_feinmaster/diag/fm_d5_within.out 2.0 "$PY" -u fm_peak.py "$PY" -u docs/LOOP_feinmaster/diag/fm_d5_within.py
