#!/usr/bin/env bash
cd "$(dirname "$(readlink -f "$0")")/.."
. tools/loop/fm_ramgate.sh
run d6_cheap docs/LOOP_feinmaster/diag/fm_d6_cheap.out 2.5 "$PY" -u fm_peak.py "$PY" -u docs/LOOP_feinmaster/diag/fm_d6_cheap.py
