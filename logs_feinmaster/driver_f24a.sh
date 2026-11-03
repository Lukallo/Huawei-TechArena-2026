#!/usr/bin/env bash
cd "$(dirname "$(readlink -f "$0")")/.."
. tools/loop/fm_ramgate.sh
D=docs/LOOP_feinmaster/diag
run f24_gate $D/fm_f24_gate.out 3.0 "$PY" -u fm_peak.py "$PY" -u $D/fm_f24_gate.py
