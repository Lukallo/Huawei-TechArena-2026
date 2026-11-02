#!/usr/bin/env bash
cd /home/user/Huawei-TechArena-2026
. tools/loop/fm_ramgate.sh
run d3_geom2b docs/LOOP_feinmaster/diag/fm_d3_geom2.out 2 "$PY" -u fm_peak.py "$PY" -u docs/LOOP_feinmaster/diag/fm_d3_geom2.py
