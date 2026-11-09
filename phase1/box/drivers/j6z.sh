#!/usr/bin/env bash
cd /home/dcvetkovic/work/nesto/Huawei-TechArena-2026
export DATA=data JOINT_VA=box/work/wolfin/up/wolfin_joint_b14_c4.npz JOINT_EV=box/work/wolfin/up/wolfin_joint_ev_b14_c7.npz POOL=adx/pool_rg/pool_r6_rg.npz D6ROWS=box/work/bu08/magpie_d6_rows.npy OUTD=box/work/j6b1/clxz BETA=12 BUA=0.45 K=192 KS=0.7 W_NC=0 TAU=0.6 NT=4
L=(); for m in va d6 ev; do for s in $(seq 0 15); do L+=("$m $s"); done; done
i=0; for j in "${L[@]}"; do set -- $j; MODE=$1 SEED=$2 .venv/bin/python -u box/work/j6b1/jules_clx.py > box/logs/j6z_$1_s$2.log 2>&1 & i=$((i+1)); [ $((i % 24)) -eq 0 ] && wait; done; wait; echo J6Z_DONE
