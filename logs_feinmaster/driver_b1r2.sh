#!/usr/bin/env bash
# coordinator 2 Nov 13:58: bayes_replica attempt 1 died at the item side (rng.choice p not summing to 1 from float32 W; fixed by float64
# renormalisation), measured peak 7.27 GB (declared 4) -> declare 8.
cd "$(dirname "$(readlink -f "$0")")/.." || exit 1
. tools/loop/fm_ramgate.sh
run fm_b1_bayes_replica_r docs/LOOP_feinmaster/diag/fm_b1_bayes_replica.out 8 python3 fm_peak.py python3 -u docs/LOOP_feinmaster/diag/fm_b1_bayes_replica.py 5.0
echo "$(date +%T) DRIVER_B1R2 finished"
