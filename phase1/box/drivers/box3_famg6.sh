#!/usr/bin/env bash
# box3: production family (family.py, tsfx24g recipe, box3's K24 caches) with vs without the G6 block; val, gate, finals.
set -e; cd "$(dirname "$0")/../.."; . .venv/bin/activate
D=box/work/k24
fam() { mode=$1; name=$2; extra=$3; [ -f $D/fam_${name}_$( [ $mode = val ] && echo VAL || echo FINAL )_DONE ] && return 0
  FEXTRA=$extra MODE=$mode DIR=$D NAME=$name SEEDS=1,2 N_THREADS=44 /usr/bin/time -v python box/box3_famx.py > box/logs/box3_fam_${name}_$mode.log 2>&1
  [ $mode = val ] && touch $D/fam_${name}_VAL_DONE; true; }
until [ -f box/work/box3/g6x_val.npz ]; do sleep 30; done
fam val box3_k24ctl "" & fam val box3_k24g6 box/work/box3/g6x_val.npz & wait
for n in box3_k24ctl box3_k24g6; do
  python box/gate.py gate --name $n --val $D/fam_${n}_pva_bag.npy --val-rows $D/fam_${n}_Rva.npy > box/logs/box3_gate_$n.log 2>&1 || true
done
until [ -f box/work/box3/g6x_final.npz ]; do sleep 30; done
fam final box3_k24ctl "" ; fam final box3_k24g6 box/work/box3/g6x_final.npz
touch box/work/box3/FAMG6_DONE
