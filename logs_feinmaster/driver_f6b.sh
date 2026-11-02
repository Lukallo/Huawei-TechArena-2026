#!/usr/bin/env bash
# fm-executor F6: scores at the standard cutoff C4 (sphfit C4 exists)
cd "$(dirname "$(readlink -f "$0")")/.." || exit 1
. tools/loop/fm_ramgate.sh
run f6_scores_c4 logs_feinmaster/fm_f6_scores_c4.log 4 N_THREADS=6 "$PY" fm_peak.py "$PY" -u fm_f6_scores.py 4 || exit 1
echo "$(date +%T) DRIVER f6b finished"
