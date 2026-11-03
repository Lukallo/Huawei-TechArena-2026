#!/usr/bin/env bash
cd "$(dirname "$(readlink -f "$0")")/.."
. tools/loop/fm_ramgate.sh
D=docs/LOOP_feinmaster/diag
export OMP_NUM_THREADS=4
run_bg d7_bayes_s1 $D/fm_d7_bayes_K192_s1.out 2.0 "$PY" -u fm_peak.py "$PY" -u $D/fm_d7_bayes.py 192 0.7 1 combo6
run_bg d7_bayes_ks5 $D/fm_d7_bayes_ks0.5_s2.out 2.0 "$PY" -u fm_peak.py "$PY" -u $D/fm_d7_bayes.py 96 0.5 2 combo6
run_bg d7_bayes_c10 $D/fm_d7_bayes_c10.out 2.0 "$PY" -u fm_peak.py "$PY" -u $D/fm_d7_bayes.py 96 0.7 0 box2_combo10bag4
wait
run d7_item $D/fm_d7_item.out 4.0 "$PY" -u fm_peak.py "$PY" -u $D/fm_d7_item.py 64
