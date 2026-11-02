#!/usr/bin/env bash
# coordinator: JOB-feinmaster-3 local gate. Put combo4_va.npy / combo6_va.npy (pool va_rowidx order) in ~/fm_combo_va/ first.
# Base = box_r7joint_refit pool (refit weights); each candidate gated alone on the same folds as gate_a2r7.log (a2r7 +0.00032 [33 26 33 36]e-5).
# Verdict = per-fold (combo - a2r7); keep >= +0.00005 with >= 3/4 folds; CSV >= +0.00015; team note >= +0.0005 (ask Nihal first).
cd "$(dirname "$(readlink -f "$0")")/.." || exit 1
. tools/loop/fm_ramgate.sh
BP=$HOME/fm_pool_r7/pool_box_r7joint_refit; RV=data/fm_pool_rva.npy; C=$HOME/fm_combo_va
for k in a2 combo4 combo6; do
  [ -f $C/${k}_va.npy ] || { echo "$(date +%T) missing $C/${k}_va.npy"; continue; }
  run_bg gate_c46_$k logs_feinmaster/gate_c46_$k.log 1.5 POOL=$BP.npz POOL_W=$BP.json python3 fm_peak.py python3 -u tools/loop/fm_gate.py $k:$C/${k}_va.npy:$RV
done
wait; echo "$(date +%T) DRIVER_C46 finished"
