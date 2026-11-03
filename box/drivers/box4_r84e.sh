#!/usr/bin/env bash
# box4 R84e (osprey 20:19): R84 seeds 4-7 with osprey's box/osprey_r84.py, the shipped 8-epoch recipe (no VARIANT), val on the
# r84v_ frames (unprefixed symlinks in box/work/r84v_osp) and final on the r84s_ frames (box/work/r84s_osp); 8 jobs in parallel.
#   nohup bash box/drivers/box4_r84e.sh > box/logs/box4_r84e.log 2>&1 &
set -e; cd "$(dirname "$0")/../.."; . .venv/bin/activate
D=box/work/r84v_osp; DF=box/work/r84s_osp
echo "=== R84e seeds 4-7 start $(date -u '+%F %T') UTC"
for s in 4 5 6 7; do
  FRAMES=$D OUT=$D SEED=$s EPOCHS=8 N_THREADS=12 python box/drivers/box4_peak.py python -u box/osprey_r84.py > box/logs/box4_r84e_val_s$s.log 2>&1 &
  MODE=final FRAMES=$DF OUT=$DF SEED=$s EPOCHS=8 N_THREADS=12 python box/drivers/box4_peak.py python -u box/osprey_r84.py > box/logs/box4_r84e_fin_s$s.log 2>&1 &
done; wait
for s in 4 5 6 7; do grep -hE "pool-order|Maximum" box/logs/box4_r84e_val_s$s.log | cut -c1-140; grep -hE "epoch 8|Maximum|Error" box/logs/box4_r84e_fin_s$s.log | cut -c1-140; done
ls $D/r84_val_seed[4-7].npy $DF/r84_ev_seed[4-7].npy $DF/r84_Rev.npy
echo "=== R84e done $(date -u '+%F %T') UTC"
