#!/usr/bin/env bash
# R60 (box3): 4-seed bag of combo13's box3_i2c_r18gb1_g6 (seeds 1-4; same caches, recipe, rows) -> box3_i2c_r18gb1_g6s4_{va,Rva,ev,Rev}
set -euo pipefail; cd /home/dcvetkovic/work/perftest/Huawei-TechArena-2026; . .venv/bin/activate
W=box/work/i2c_r18gb1; N=i2c_r18gb1_g6s4; L=box/logs/i2c_r18gb1_s4
FEXTRA=box/work/box3/g6x_val.npz MODE=val DIR=$W NAME=$N SEEDS=1,2,3,4 N_THREADS=90 python box/box3_famx.py > $L.fam.log 2>&1
echo "$(date -u '+%F %T') val done: $(grep -oE 'bag AUC [0-9.]+' $L.fam.log | tail -1)"
FEXTRA=box/work/box3/g6x_final.npz MODE=final DIR=$W NAME=$N SEEDS=1,2,3,4 N_THREADS=90 python box/box3_famx.py > $L.famfinal.log 2>&1
echo "$(date -u '+%F %T') finals done"
python box/pretest.py --name box3_i2c_r18gb1_g6s4_c13 --val $W/fam_${N}_pva_bag.npy --val-rows $W/fam_${N}_Rva.npy --base box/work/combo13/combo13_va.npy 2>&1 | grep -E "^PRETEST|alone"
