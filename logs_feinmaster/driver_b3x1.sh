#!/usr/bin/env bash
# fm-bomb-3: H3 drift, H1 mixture, H2 item radius (fm_b3_struct.py).
cd "$(dirname "$(readlink -f "$0")")/.." || exit 1
. tools/loop/fm_ramgate.sh
D=docs/LOOP_feinmaster/diag
run fm_b3_drift $D/fm_b3_drift.out 3 python3 fm_peak.py python3 $D/fm_b3_struct.py drift
run fm_b3_mix10 $D/fm_b3_mix10.out 3 python3 fm_peak.py python3 $D/fm_b3_struct.py mix 0.1
run fm_b3_rad20 $D/fm_b3_rad20.out 3 python3 fm_peak.py python3 $D/fm_b3_struct.py rad 20
run fm_b3_mix25 $D/fm_b3_mix25.out 3 python3 fm_peak.py python3 $D/fm_b3_struct.py mix 0.25
echo "$(date +%T) DRIVER_B3X1 finished"
