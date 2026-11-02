#!/usr/bin/env bash
# fm-executor: gate control = the fixed-weight r6_rg blend itself as a candidate (measures the fixed-weight artefact)
cd /home/user/Huawei-TechArena-2026 || exit 1
. tools/loop/fm_ramgate.sh
run gate_ctrlblend logs_feinmaster/gate_ctrlblend.log 1.5 "$PY" -u tools/loop/fm_gate.py ctrlblend:data/fm_ctrl_blend_va.npy:data/fm_pool_rva.npy
echo "$(date +%T) DRIVER5 finished"
