#!/usr/bin/env bash
# coordinator: A2 seed stability gates over box_r7joint_refit (run after driver_a2s); control = gate_r7ctrl.log (+0.00004 [4 2 3 5]e-5)
cd "$(dirname "$(readlink -f "$0")")/.." || exit 1
. tools/loop/fm_ramgate.sh
BP=$HOME/fm_pool_r7/pool_box_r7joint_refit; RV=data/fm_pool_rva.npy
run a2s_build docs/LOOP_feinmaster/diag/fm_a2s_build.out 2 python3 fm_peak.py python3 -u docs/LOOP_feinmaster/diag/fm_a2s_build.py || exit 1
for k in s0 s1 s2 s3 s4 avg; do run_bg gate_a2s_$k logs_feinmaster/gate_a2s_$k.log 1.5 POOL=$BP.npz POOL_W=$BP.json python3 fm_peak.py python3 -u tools/loop/fm_gate.py a2s_$k:data/fm_a2s_r7_${k}_va.npy:$RV; done
wait; echo "$(date +%T) DRIVER_A2SG finished"
