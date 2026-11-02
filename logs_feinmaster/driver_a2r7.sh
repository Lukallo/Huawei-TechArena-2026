#!/usr/bin/env bash
# coordinator: A2 over box_r7joint_refit (JOB-feinmaster-2). Pool unzipped in ~/fm_pool_r7/. Run only after the export lands.
cd "$(dirname "$(readlink -f "$0")")/.." || exit 1
. tools/loop/fm_ramgate.sh
BP=$HOME/fm_pool_r7/pool_box_r7joint_refit; R=data/fm_pool_rva.npy
BOXPOOL=$BP run fm_a2_r7regate docs/LOOP_feinmaster/diag/fm_a2_r7regate.out 4 python3 fm_peak.py python3 -u docs/LOOP_feinmaster/diag/fm_a2_r7regate.py || exit 1
GT="POOL=$BP.npz POOL_W=$BP.json python3 fm_peak.py python3 -u tools/loop/fm_gate.py"
run_bg gate_a2r7 logs_feinmaster/gate_a2r7.log 1.5 $GT a2r7:data/fm_a2r7_va.npy:$R:data/fm_a2r7_ev.npy
run_bg gate_a1r7 logs_feinmaster/gate_a1r7.log 1.5 $GT a1r7:data/fm_a1r7_va.npy:$R:data/fm_a1r7_ev.npy
run_bg gate_a1r7j logs_feinmaster/gate_a1r7j.log 1.5 $GT a1r7:data/fm_a1r7_va.npy:$R:data/fm_a1r7_ev.npy j14:data/fm_j14cen_va.npy:$R:data/fm_j14cen_ev.npy
run_bg gate_r7ctrl logs_feinmaster/gate_r7ctrl.log 1.5 $GT r7blend:data/fm_r7blend_va.npy:$R:data/fm_r7blend_ev.npy
wait; echo "$(date +%T) DRIVER_A2R7 finished"
