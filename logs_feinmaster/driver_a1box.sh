#!/usr/bin/env bash
# coordinator 2 Nov: A1 over the box_auto_2 pool (JOB-feinmaster-1): residual view, then fm_gate with the box pool as base (A1box + blend control)
cd "$(dirname "$(readlink -f "$0")")/.." || exit 1
. tools/loop/fm_ramgate.sh
BP=$HOME/fm_pool_box2/pool_box_auto_2
run fm_a1_boxregate docs/LOOP_feinmaster/diag/fm_a1_boxregate.out 4 python3 fm_peak.py python3 -u docs/LOOP_feinmaster/diag/fm_a1_boxregate.py || exit 1
run_bg gate_a1box logs_feinmaster/gate_a1box.log 3 POOL=$BP.npz POOL_W=$BP.json python3 fm_peak.py python3 -u tools/loop/fm_gate.py a1box:data/fm_a1box_va.npy:data/fm_pool_rva.npy:data/fm_a1box_ev.npy
run_bg gate_boxctrl logs_feinmaster/gate_boxctrl.log 3 POOL=$BP.npz POOL_W=$BP.json python3 fm_peak.py python3 -u tools/loop/fm_gate.py boxblend:data/fm_boxblend_va.npy:data/fm_pool_rva.npy:data/fm_boxblend_ev.npy
wait; echo "$(date +%T) DRIVER_A1BOX finished"
