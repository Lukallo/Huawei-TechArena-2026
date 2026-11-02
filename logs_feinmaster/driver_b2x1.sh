#!/usr/bin/env bash
# fm-bomb-2 H1 (record of the command that was launched inline via nohup bash -c): per-user has-click trait test.
cd "$(dirname "$(readlink -f "$0")")/.." || exit 1
. tools/loop/fm_ramgate.sh
run fm_b2_hc docs/LOOP_feinmaster/diag/fm_b2_hc.out 2 python3 fm_peak.py python3 docs/LOOP_feinmaster/diag/fm_b2_hc.py
