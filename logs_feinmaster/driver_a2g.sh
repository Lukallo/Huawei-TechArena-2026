#!/usr/bin/env bash
# fm-builder 2 Nov: A2 gates, one-column combos with eval columns; r6_rg writes CSV, box gated as candidate
cd "$(dirname "$(readlink -f "$0")")/.." || exit 1
. tools/loop/fm_ramgate.sh
BP=$HOME/fm_pool_box2/pool_box_auto_2
RV=data/fm_pool_rva.npy
run_bg gate_a2_r6 logs_feinmaster/gate_a2_r6.log 1.5 python3 fm_peak.py python3 -u tools/loop/fm_gate.py a1joint14:data/fm_a1joint14_va.npy:$RV:data/fm_a1joint14_ev.npy --csv submission_feinmaster_a1joint14.csv
run_bg gate_a2_box logs_feinmaster/gate_a2_box.log 1.5 env POOL=$BP.npz POOL_W=$BP.json python3 fm_peak.py python3 -u tools/loop/fm_gate.py a1boxjoint14:data/fm_a1boxjoint14_va.npy:$RV:data/fm_a1boxjoint14_ev.npy
wait; echo "$(date +%T) DRIVER_A2G finished"
