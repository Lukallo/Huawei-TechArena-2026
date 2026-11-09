#!/usr/bin/env bash
# box5 R58 post-step: when both K24 R58 families finish, evaluate each vs the control box5_k24g6s12 (box/box5_r58_eval.py: standalone,
# within-slate on the cold slices, pretest over combo13) and upload their val sides.
set -uo pipefail; cd "$(dirname "$0")/../.."; . .venv/bin/activate; K=box/work/k24
until [ -f $K/fam_box5_r58all6_k24g6_VAL_DONE ] && [ -f $K/fam_box5_r58c14_k24g6_VAL_DONE ]; do
  for A in all6 c14; do grep -q Traceback box/logs/box5_fam_box5_r58${A}_k24g6.log && { echo "R58 $A FAILED"; exit 1; }; done; sleep 20; done
for A in all6 c14; do N=box5_r58${A}_k24g6; echo "=== $N: $(grep -h 'VAL ' box/logs/box5_fam_$N.log)"
  python box/box5_r58_eval.py $K/fam_box5_k24g6s12_pva_bag.npy $K/fam_box5_k24g6s12_Rva.npy $K/fam_${N}_pva_bag.npy $K/fam_${N}_Rva.npy box/work/combo13/combo13_va.npy
  U=box/work/box5_upload; cp $K/fam_${N}_pva_bag.npy $U/${N}_va.npy; cp $K/fam_${N}_Rva.npy $U/${N}_Rva.npy
  for f in va Rva; do python box/ghrel.py upload box-results $U/${N}_$f.npy >/dev/null; done; echo "uploaded ${N}_{va,Rva}"; done
echo "=== R58 post done $(date -u '+%F %T') UTC"
