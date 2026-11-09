#!/usr/bin/env bash
# After box/drivers/j6_h1di.sh: convert + gate h1di_mf and h1di_item2vec. Done marker box/work/j6_h1di/GATED
cd "$(dirname "$0")/../.."; W=box/work/j6_h1di
until [ -f $W/FINAL_DONE ]; do sleep 60; done
for m in mf item2vec; do
  .venv/bin/python box/ext2fam.py h1di_$m $W/val_$m.csv $W/final_$m.csv --score-col ${m}_score
  .venv/bin/python box/gate.py gate --name h1di_$m --val data/box/h1di_${m}_va.npy --val-rows data/box/h1di_${m}_Rva.npy | tee $W/gate_$m.txt
done
touch $W/GATED
