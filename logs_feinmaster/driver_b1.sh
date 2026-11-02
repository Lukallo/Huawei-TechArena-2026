#!/usr/bin/env bash
cd "$(dirname "$(readlink -f "$0")")/.." || exit 1
. tools/loop/fm_ramgate.sh
run fm_b1_bayes_replica docs/LOOP_feinmaster/diag/fm_b1_bayes_replica.out 4 python3 fm_peak.py python3 docs/LOOP_feinmaster/diag/fm_b1_bayes_replica.py 5.0
