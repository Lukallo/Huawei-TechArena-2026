#!/usr/bin/env bash
# fm-bomb-2 H3: full joint MAP (users and items free), gate over A1.
cd "$(dirname "$(readlink -f "$0")")/.." || exit 1
. tools/loop/fm_ramgate.sh
D=docs/LOOP_feinmaster/diag
run fm_b2_joint_6 $D/fm_b2_joint_6.out 4 python3 fm_peak.py python3 $D/fm_b2_joint.py 6 4
echo "$(date +%T) DRIVER_B2X3 finished"
