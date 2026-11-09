#!/usr/bin/env bash
# box3 J40c: production exposure family + G6 (box/box3_famx.py) on other TARGET POPULATIONS (family.py ROWSEL):
# delay48 = training targets >= 48 h after their cutoff; evalw = rows reweighted to eval's target-delay mix. Seeds 1,2, box3 K24 caches.
# val -> house gate vs pool + kept; finals only if asked. Compare with box3_k24g6 (ROWSEL none, same seeds): 0.81470, +0.00007.
set -e; cd "$(dirname "$0")/../.."; . .venv/bin/activate
D=box/work/k24
run() { ROWSEL=$1 FEXTRA=box/work/box3/g6x_val.npz MODE=val DIR=$D NAME=box3_k24g6_$1 SEEDS=1,2 N_THREADS=44 BOX_SLOTS=4 \
  /usr/bin/time -v python box/box3_famx.py > box/logs/box3_j40c_$1.log 2>&1
  python box/gate.py gate --name box3_k24g6_$1 --val $D/fam_box3_k24g6_$1_pva_bag.npy --val-rows $D/fam_box3_k24g6_$1_Rva.npy > box/logs/box3_gate_j40c_$1.log 2>&1 || true; }
run delay48 & run evalw & wait
touch box/work/box3/J40C_VAL_DONE
