#!/usr/bin/env bash
# fm-builder 2 Nov: A2 eval joint MAP fits (C7, all train events + warm-up incl. eval histories), beta 14 then 9
cd "$(dirname "$(readlink -f "$0")")/.." || exit 1
. tools/loop/fm_ramgate.sh
run a2_joint_b14_ev logs_feinmaster/a2_joint_b14_ev.log 3 python3 fm_peak.py python3 -u fm_a2_joint.py 14 2 ev || exit 1
run a2_joint_b9_ev logs_feinmaster/a2_joint_b9_ev.log 3 python3 fm_peak.py python3 -u fm_a2_joint.py 9 2 ev || exit 1
echo "$(date +%T) DRIVER_A2 finished"
