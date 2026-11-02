#!/usr/bin/env bash
cd "$(dirname "$(readlink -f "$0")")/.."
. tools/loop/fm_ramgate.sh
D=docs/LOOP_feinmaster/diag
export N_THREADS=4
run_bg d6_expo $D/fm_d6_expo.out 3.0 "$PY" -u fm_peak.py "$PY" -u $D/fm_d6_joint.py expo
run_bg d6_base $D/fm_d6_base.out 2.0 "$PY" -u fm_peak.py "$PY" -u $D/fm_d6_joint.py base
run_bg d6_cfit $D/fm_d6_cfit.out 2.0 "$PY" -u fm_peak.py "$PY" -u $D/fm_d6_joint.py cfit
wait
run_bg d6_cuser $D/fm_d6_cuser2.out 2.0 "$PY" -u fm_peak.py "$PY" -u $D/fm_d6_joint.py cuser 2
run_bg d6_prior $D/fm_d6_prior0.5.out 2.0 "$PY" -u fm_peak.py "$PY" -u $D/fm_d6_joint.py prior 0.5
run_bg d6_prior2 $D/fm_d6_prior0.1.out 2.0 "$PY" -u fm_peak.py "$PY" -u $D/fm_d6_joint.py prior 0.1
wait
