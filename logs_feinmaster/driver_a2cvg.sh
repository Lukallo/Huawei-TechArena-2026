#!/usr/bin/env bash
# coordinator: A2 honest g (cross-fitted inside fm_gate folds) over r6_rg and box_auto_2
cd "$(dirname "$(readlink -f "$0")")/.." || exit 1
. tools/loop/fm_ramgate.sh
D=docs/LOOP_feinmaster/diag; BP=$HOME/fm_pool_box2/pool_box_auto_2
run_bg a2cvg_r6 $D/fm_a2_cvg_r6.out 1.5 POOL=$HOME/fm_pool/pool_r6_rg.npz python3 fm_peak.py python3 -u $D/fm_a2_cvg.py data/fm_exporesid_va.npy 0.105
run_bg a2cvg_box $D/fm_a2_cvg_box.out 1.5 POOL=$BP.npz POOL_W=$BP.json python3 fm_peak.py python3 -u $D/fm_a2_cvg.py data/fm_a1box_va.npy 0.08875
wait; echo "$(date +%T) DRIVER_A2CVG finished"
