#!/usr/bin/env bash
cd "$(dirname "$(readlink -f "$0")")/.."
. tools/loop/fm_ramgate.sh
run d4_itemblend docs/LOOP_feinmaster/diag/fm_d4_itemblend.out 1.5 "$PY" -u fm_peak.py "$PY" -u docs/LOOP_feinmaster/diag/fm_d4_itemblend.py
