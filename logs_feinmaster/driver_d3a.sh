#!/usr/bin/env bash
cd /home/user/Huawei-TechArena-2026
. tools/loop/fm_ramgate.sh
run d3_geom docs/LOOP_feinmaster/diag/fm_d3_geom.out 2 "$PY" -u fm_peak.py "$PY" -u docs/LOOP_feinmaster/diag/fm_d3_geom.py
