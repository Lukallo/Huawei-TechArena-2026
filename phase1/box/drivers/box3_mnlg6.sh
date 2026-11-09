#!/usr/bin/env bash
# box3: MNL exposure net (r5b_slatenet_expo.py via box/box3_mnlx.py) on box3's K24 val cache, control vs +G6, seed 0; gate both.
set -e; cd "$(dirname "$0")/../.."; . .venv/bin/activate
D=box/work/k24; W=box/work/box3
run() { EXPO_TR=$W/mx_$1_tr.npy EXPO_VA=$W/mx_$1_va.npy LOSS=mnl SEED=0 TAG=box3_mnlx_$1 DATA_DIR=$D CACHE_PRE=v_ N_THREADS=44 \
  /usr/bin/time -v python box/box3_mnlx.py val > box/logs/box3_mnlx_$1.log 2>&1; }
run ctl & run g6 & wait
for a in ctl g6; do
  python box/gate.py gate --name box3_mnlx_$a --val $D/v_box3_mnlx_${a}_va_seed0.npy --val-rows $D/v_Rva.npy > box/logs/box3_gate_mnlx_$a.log 2>&1 || true
done
touch $W/MNLG6_DONE
