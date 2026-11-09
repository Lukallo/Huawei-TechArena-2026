#!/usr/bin/env bash
# osprey (box6) p4: data-weighting / population families on the production K24 exposure family (box/osprey_famw.py), SEEDS 1,2,
# val; screen = alone >= 0.810 and within rho vs combo9 <= 0.95, then house gate ADDED to the exact combo9 set (18 fam).
# Reference: plain production family on box6 K24 = mg_b17_m0 (0.81436).
set -uo pipefail
cd "$(dirname "$0")/../.."; . .venv/bin/activate
D=box/work/k24; PK=box/drivers/box6_peak.py; L=box/logs; K9=../box6_dl/c9/kept_combo9_local.json
fam() { n=osp4_$1; w=$2; [ -f $D/fam_${n}_VAL_DONE ] || OSPW=$w MODE=val DIR=$D NAME=$n SEEDS=1,2 N_THREADS=${NT:-20} BOX_SLOTS=8 \
    python $PK python -u box/osprey_famw.py > $L/${n}.log 2>&1
  bash box/drivers/box6_gate.sh $K9 gate --name ${n}_c9 --val $PWD/$D/fam_${n}_pva_bag.npy --val-rows $PWD/$D/fam_${n}_Rva.npy > $L/${n}_gate_c9.log 2>&1
  echo "$1 [$w]: $(grep -hE 'OSPW|VAL ' $L/${n}.log | tr '\n' ' ' | cut -c1-230) || c9: $(grep -hE 'alone|house refit|^GATE' $L/${n}_gate_c9.log | tr '\n' ' ' | cut -c1-260)"; }
for a in ${ARMS:-"nc03:nc:0.3" "nc3:nc:3" "skip03:skip:0.3" "first:first"}; do fam ${a%%:*} ${a#*:} & done; wait
echo "OSPREY_P4_DONE $(date -u +%T)"
