#!/usr/bin/env bash
cd /home/user/Huawei-TechArena-2026
. tools/loop/fm_ramgate.sh
run d4_struct docs/LOOP_feinmaster/diag/fm_d4_struct.out 1.5 "$PY" -u fm_peak.py "$PY" -u docs/LOOP_feinmaster/diag/fm_d4_struct.py
