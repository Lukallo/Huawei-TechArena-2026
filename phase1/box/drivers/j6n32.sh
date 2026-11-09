#!/usr/bin/env bash
# box1 (Marsellus 12:57): J6-n16's extra seeds 16-31 (va / ev / d6), identical settings (jules_clx W_NC 0 TAU 0 = J6) -> 32-seed J6
cd /home/dcvetkovic/work/nesto/Huawei-TechArena-2026
export DATA=data JOINT_VA=box/work/wolfin/up/wolfin_joint_b14_c4.npz JOINT_EV=box/work/wolfin/up/wolfin_joint_ev_b14_c7.npz POOL=adx/pool_rg/pool_r6_rg.npz D6ROWS=box/work/bu08/magpie_d6_rows.npy OUTD=box/work/j6b1/clx BETA=12 BUA=0.45 K=96 KS=0.7 TAU=0 W_NC=0 NT=4
L=(); for m in va d6 ev; do for s in $(seq 16 31); do L+=("$m $s"); done; done
i=0; for j in "${L[@]}"; do set -- $j; MODE=$1 SEED=$2 .venv/bin/python -u box/work/j6b1/jules_clx.py > box/logs/j6n32_$1_s$2.log 2>&1 & i=$((i+1)); [ $((i % 24)) -eq 0 ] && wait; done; wait; echo J6N32_DONE
