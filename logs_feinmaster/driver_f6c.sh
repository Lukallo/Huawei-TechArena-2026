#!/usr/bin/env bash
# fm-executor F6: scores at the far cutoff C1 (after driver_f6a's sphfit), then the gate script once C4 scores exist
cd "$(dirname "$(readlink -f "$0")")/.." || exit 1
. tools/loop/fm_ramgate.sh
until [ -f logs_feinmaster/done/f6_lsph_k24_d1 ]; do sleep 30; done
run f6_scores_c1 logs_feinmaster/fm_f6_scores_c1.log 4 N_THREADS=8 "$PY" fm_peak.py "$PY" -u fm_f6_scores.py 1 || exit 1
until [ -f logs_feinmaster/done/f6_scores_c4 ]; do sleep 30; done
run f6_gate logs_feinmaster/fm_f6_gate.log 3 "$PY" fm_peak.py "$PY" -u fm_f6_gate.py || exit 1
echo "$(date +%T) DRIVER f6c finished"
