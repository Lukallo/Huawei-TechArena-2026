#!/usr/bin/env bash
# fm-executor F6 (replaces driver_f6c, stopped before it ran anything): C4 rerun with the pool's tie rule, C1 scores, then the gate
cd "$(dirname "$(readlink -f "$0")")/.." || exit 1
. tools/loop/fm_ramgate.sh
run f6_scores_c4r logs_feinmaster/fm_f6_scores_c4.log 4 N_THREADS=6 "$PY" fm_peak.py "$PY" -u fm_f6_scores.py 4 || exit 1
until [ -f logs_feinmaster/done/f6_lsph_k24_d1 ]; do sleep 30; done
run f6_scores_c1 logs_feinmaster/fm_f6_scores_c1.log 4 N_THREADS=8 "$PY" fm_peak.py "$PY" -u fm_f6_scores.py 1 || exit 1
run f6_gate logs_feinmaster/fm_f6_gate.log 3 "$PY" fm_peak.py "$PY" -u fm_f6_gate.py || exit 1
echo "$(date +%T) DRIVER f6d finished"
