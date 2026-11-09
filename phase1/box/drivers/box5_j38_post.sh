#!/usr/bin/env bash
# J38 follow-up (box5): after box5_j26k16a_s23.sh, gate the 4-seed J26a K16 as a REPLACEMENT for the 2-seed box5_j26k16a
# (candidate on top of pool + live kept + box5_j26k16a w8: ~0 = same information, i.e. a free variance-only swap) and upload it
# under the QUEUE name box5_j26k16a4s_{va,Rva,ev,Rev}.npy.
#   nohup bash box/drivers/box5_j38_post.sh > box/logs/box5_j38_post.log 2>&1 &
set -euo pipefail; cd "$(dirname "$0")/../.."; . .venv/bin/activate
until grep -q "4-seed done" box/logs/box5_j26k16a_s23.log 2>/dev/null; do pgrep -f box5_j26k16a_s23.sh >/dev/null || { echo "s23 driver gone"; exit 1; }; sleep 30; done
C=$(pwd -P)/box/work/k16; N=box5_j26k16a4; g=box/logs/box5_gate_${N}_live8_plus_j26a2.log
[ -s $g ] || bash box/drivers/box5_gate.sh box5_kept/kept_live8_plus_j26a2.json gate --name ${N}_vs_live8_plus_j26a2 \
    --val $C/v_${N}_va.npy --val-rows $C/v_Rva.npy > $g 2>&1 || true
echo "  ${N} vs live8 + 2-seed j26a: $(grep -h -E '^GATE|alone|house refit' $g | tr '\n' ' ')"
U=box/work/box5_upload; S=box5_j26k16a4s
cp $C/v_${N}_va.npy $U/${S}_va.npy; cp $C/v_Rva.npy $U/${S}_Rva.npy; cp $C/${N}_ev.npy $U/${S}_ev.npy; cp $C/final_Rev.npy $U/${S}_Rev.npy
for f in va Rva ev Rev; do python box/ghrel.py upload box-results $U/${S}_$f.npy; done
echo "=== J38 post done $(date -u '+%F %T') UTC"
