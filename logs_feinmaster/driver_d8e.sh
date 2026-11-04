#!/usr/bin/env bash
# fm-discoverer round 8 (F34): F24-type user posterior predictive at the held-out-NLL-best (beta 8, c 4.0) of the unit-sphere MNL
cd "$(dirname "$(readlink -f "$0")")/.." || exit 1
. tools/loop/fm_ramgate.sh
D=docs/LOOP_feinmaster/diag
run d8_b8_s0 logs_feinmaster/d8_b8_s0.log 3 env FM_B=8 FM_C=4.0 FM_TAG=_B8c4 python3 fm_peak.py python3 -u $D/fm_d8_ubeta.py 96 0.7 0 0
run d8_b8_s2 logs_feinmaster/d8_b8_s2.log 3 env FM_B=8 FM_C=4.0 FM_TAG=_B8c4 python3 fm_peak.py python3 -u $D/fm_d8_ubeta.py 96 0.5 2 0
run d8_b8_s1 logs_feinmaster/d8_b8_s1.log 3 env FM_B=8 FM_C=4.0 FM_TAG=_B8c4 python3 fm_peak.py python3 -u $D/fm_d8_ubeta.py 192 0.7 1 0
echo "$(date +%T) DRIVER_D8E finished"
