#!/usr/bin/env bash
# STACK-1 chain (after box5_stack1.sh): acceptance chain from the unswapped rebuilds must hit B 87d5c751 / B+L22 f6d59085 / +C2 f7b9d39c;
# then the same chain on the gated P5g / P11cg / P10g -> box5_STACK1.csv.
set -euo pipefail; cd "$(dirname "$0")/../.."; W=box/work/stack1; PY=".venv/bin/python -I"; L22=../box5_dl/l22/x/data/r8/d6; C2=../box5_dl/srs5/x/data
chain() {  # $1 P5 $2 P11c $3 P10 $4 out-prefix
  $PY box/final/raymond_blend_multi.py $4_B.csv $1:0.25 $2:1.25 $3:-0.5
  $PY box/final/raymond_add_col.py $4_B.csv $L22/lev2_L22B30_va.npy $L22/lev2_L22B30_ev.npy 0.010 $4_BL22.csv
  $PY box/final/raymond_add_col.py $4_BL22.csv $C2/fable5_carry_d6.npy $C2/fable5_carry_ev_poolorder.npy -0.010 $4_BL22_C2.csv
  md5sum $4_B.csv $4_BL22.csv $4_BL22_C2.csv; }
chain $W/p5_accept/P5.csv $W/P11c_acc.csv $W/P10_acc.csv $W/acc
for p in "acc_B.csv 87d5c7515b4c87ee69a919f7b64e6ad8" "acc_BL22.csv f6d59085f8c8f7df8d2e9268e0619958" "acc_BL22_C2.csv f7b9d39ced3632ba2ce4298deff9a2ae"; do
  set -- $p; [ "$(md5sum $W/$1 | cut -c1-32)" = "$2" ] && echo "ACCEPT $1 == $2" || { echo "ACCEPT FAIL $1"; exit 1; }; done
chain $W/P5g.csv $W/P11cg.csv $W/P10g.csv $W/g
cp $W/g_BL22_C2.csv $W/box5_STACK1.csv; md5sum $W/box5_STACK1.csv; echo "STACK1 chain done"
