#!/usr/bin/env bash
# fm-executor: F1 joint (old level + history diff) residual, then fm_gate of joint and old-level control
cd "$(dirname "$(readlink -f "$0")")/.." || exit 1
. tools/loop/fm_ramgate.sh
run f1_joint logs_feinmaster/fm_f1_joint.log 2.5 "$PY" fm_peak.py "$PY" -u fm_f1_joint.py || exit 1
run gate_f1joint logs_feinmaster/gate_f1joint.log 1.5 "$PY" -u tools/loop/fm_gate.py f1joint:data/fm_f1_joint_va.npy:data/fm_pool_rva.npy
run gate_f1oldlvl logs_feinmaster/gate_f1oldlvl.log 1.5 "$PY" -u tools/loop/fm_gate.py f1oldlvl:data/fm_f1_oldlvl_va.npy:data/fm_pool_rva.npy
echo "$(date +%T) DRIVER3 finished"
