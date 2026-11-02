#!/usr/bin/env bash
cd "$(dirname "$(readlink -f "$0")")/.."
. tools/loop/fm_ramgate.sh
run d4_far docs/LOOP_feinmaster/diag/fm_d4_far.out 2.0 "$PY" -u fm_peak.py "$PY" -u docs/LOOP_feinmaster/diag/fm_d4_far.py
run d4_delay docs/LOOP_feinmaster/diag/fm_d4_delay.out 2.0 "$PY" -u fm_peak.py "$PY" -u docs/LOOP_feinmaster/diag/fm_d4_delay.py
