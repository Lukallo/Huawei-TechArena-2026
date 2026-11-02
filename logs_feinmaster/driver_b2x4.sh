#!/usr/bin/env bash
# fm-bomb-2 H3 beta scan: joint MAP at beta 4 and 9, 2 outer rounds.
cd "$(dirname "$(readlink -f "$0")")/.." || exit 1
. tools/loop/fm_ramgate.sh
D=docs/LOOP_feinmaster/diag
run fm_b2_joint_4 $D/fm_b2_joint_4.out 4 python3 fm_peak.py python3 $D/fm_b2_joint.py 4 2
run fm_b2_joint_9 $D/fm_b2_joint_9.out 4 python3 fm_peak.py python3 $D/fm_b2_joint.py 9 2
echo "$(date +%T) DRIVER_B2X4 finished"
