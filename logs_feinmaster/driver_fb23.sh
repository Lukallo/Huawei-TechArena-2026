#!/usr/bin/env bash
# fm-executor 2 Nov: FB2.3 joint MAP val scores, residual/cohorts, then fm_gate pairs over r6_rg (A1) and box_auto_2 (a1box)
cd "$(dirname "$(readlink -f "$0")")/.." || exit 1
. tools/loop/fm_ramgate.sh
BP=$HOME/fm_pool_box2/pool_box_auto_2
RV=data/fm_pool_rva.npy
run fb23_scores logs_feinmaster/fb23_scores.log 3 python3 fm_peak.py python3 -u fm_fb23_scores.py || exit 1
run_bg gate_fb23_r6_j14 logs_feinmaster/gate_fb23_r6_j14.log 1.5 python3 fm_peak.py python3 -u tools/loop/fm_gate.py exporesid:data/fm_exporesid_va.npy:$RV joint14:data/fm_joint_b14_va.npy:$RV
run_bg gate_fb23_r6_j9 logs_feinmaster/gate_fb23_r6_j9.log 1.5 python3 fm_peak.py python3 -u tools/loop/fm_gate.py exporesid:data/fm_exporesid_va.npy:$RV joint9:data/fm_joint_b9_va.npy:$RV
run_bg gate_fb23_r6_combo logs_feinmaster/gate_fb23_r6_combo.log 1.5 python3 fm_peak.py python3 -u tools/loop/fm_gate.py a1joint14:data/fm_a1joint14_va.npy:$RV
run_bg gate_fb23_box_j14 logs_feinmaster/gate_fb23_box_j14.log 1.5 env POOL=$BP.npz POOL_W=$BP.json python3 fm_peak.py python3 -u tools/loop/fm_gate.py a1box:data/fm_a1box_va.npy:$RV joint14:data/fm_joint_b14_va.npy:$RV
run_bg gate_fb23_box_j9 logs_feinmaster/gate_fb23_box_j9.log 1.5 env POOL=$BP.npz POOL_W=$BP.json python3 fm_peak.py python3 -u tools/loop/fm_gate.py a1box:data/fm_a1box_va.npy:$RV joint9:data/fm_joint_b9_va.npy:$RV
run_bg gate_fb23_box_combo logs_feinmaster/gate_fb23_box_combo.log 1.5 env POOL=$BP.npz POOL_W=$BP.json python3 fm_peak.py python3 -u tools/loop/fm_gate.py a1boxjoint14:data/fm_a1boxjoint14_va.npy:$RV
wait; echo "$(date +%T) DRIVER_FB23 finished"
