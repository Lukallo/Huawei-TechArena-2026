#!/usr/bin/env bash
# fm-bomb-1 H3: item-side exact posterior predictive (MCMC) on the replica, users known. No real data.
cd "$(dirname "$(readlink -f "$0")")/.." || exit 1
. tools/loop/fm_ramgate.sh
D=docs/LOOP_feinmaster/diag
run fm_b1_item_bayes_5_110 $D/fm_b1_item_bayes_5_110.out 2 python3 fm_peak.py python3 $D/fm_b1_item_bayes.py 5 110
run fm_b1_item_bayes_8_110 $D/fm_b1_item_bayes_8_110.out 2 python3 fm_peak.py python3 $D/fm_b1_item_bayes.py 8 110
run fm_b1_item_bayes_5_220 $D/fm_b1_item_bayes_5_220.out 2 python3 fm_peak.py python3 $D/fm_b1_item_bayes.py 5 220
echo "$(date +%T) DRIVER_B1X1 finished"
