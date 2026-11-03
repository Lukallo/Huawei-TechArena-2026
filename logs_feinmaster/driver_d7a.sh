#!/usr/bin/env bash
cd "$(dirname "$(readlink -f "$0")")/.."
. tools/loop/fm_ramgate.sh
D=docs/LOOP_feinmaster/diag
run d7_bayes $D/fm_d7_bayes.out 4.0 "$PY" -u fm_peak.py "$PY" -u $D/fm_d7_bayes.py 96 0.7
