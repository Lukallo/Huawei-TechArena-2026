#!/usr/bin/env bash
# fm-discoverer round 8 (F32): per-user beta posterior predictive inside the outside-option MNL, val side, sequential (5 threads)
cd "$(dirname "$(readlink -f "$0")")/.." || exit 1
. tools/loop/fm_ramgate.sh
D=docs/LOOP_feinmaster/diag
run d8_ubeta_s0 logs_feinmaster/d8_ubeta_s0.log 3 python3 fm_peak.py python3 -u $D/fm_d8_ubeta.py 192 0.7 0 0.45
run d8_ubeta_s1 logs_feinmaster/d8_ubeta_s1.log 3 python3 fm_peak.py python3 -u $D/fm_d8_ubeta.py 192 0.5 2 0.45
run d8_ubeta_s2 logs_feinmaster/d8_ubeta_s2.log 3 python3 fm_peak.py python3 -u $D/fm_d8_ubeta.py 192 0.7 1 0.45
run d8_ubeta_b25 logs_feinmaster/d8_ubeta_b25.log 3 python3 fm_peak.py python3 -u $D/fm_d8_ubeta.py 192 0.7 0 0.25
echo "$(date +%T) DRIVER_D8B finished"
