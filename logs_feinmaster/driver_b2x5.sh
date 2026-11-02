#!/usr/bin/env bash
# fm-bomb-2 H3: beta 14 joint MAP, then multi-beta gate.
cd "$(dirname "$(readlink -f "$0")")/.." || exit 1
. tools/loop/fm_ramgate.sh
D=docs/LOOP_feinmaster/diag
run fm_b2_joint_14 $D/fm_b2_joint_14.out 4 python3 fm_peak.py python3 $D/fm_b2_joint.py 14 2
run fm_b2_jointmix $D/fm_b2_jointmix.out 2 python3 fm_peak.py python3 $D/fm_b2_jointmix.py 4 6 9 14
echo "$(date +%T) DRIVER_B2X5 finished"
