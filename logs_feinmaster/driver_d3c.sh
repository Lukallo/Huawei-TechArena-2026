#!/usr/bin/env bash
cd /home/user/Huawei-TechArena-2026
. tools/loop/fm_ramgate.sh
run d3_ctx2 docs/LOOP_feinmaster/diag/fm_d3_ctx.out 2 "$PY" -u fm_peak.py "$PY" -u docs/LOOP_feinmaster/diag/fm_d3_ctx.py
run d3_geom2 docs/LOOP_feinmaster/diag/fm_d3_geom2.out 2 "$PY" -u fm_peak.py "$PY" -u docs/LOOP_feinmaster/diag/fm_d3_geom2.py
