#!/usr/bin/env bash
cd "$(dirname "$0")/../.."
export DATA=data JOINT_VA=box/work/wolfin/up/wolfin_joint_b14_c4.npz JOINT_EV=box/work/wolfin/up/wolfin_joint_ev_b14_c7.npz POOL=adx/pool_rg/pool_r6_rg.npz D6ROWS=box/work/bu08/magpie_d6_rows.npy OUTD=box/work/j6b1/clx BETA=12 BUA=0.45 K=96 KS=0.7 TAU=0 NT=4
L=(); for nc in 1 0; do for m in va d6 ev; do for s in $(seq 0 15); do L+=("$nc $m $s"); done; done; done
i=0; for j in "${L[@]}"; do set -- $j; W_NC=$1 MODE=$2 SEED=$3 .venv/bin/python -u box/work/j6b1/jules_clx.py > box/logs/j6nc_nc$1_$2_s$3.log 2>&1 & i=$((i+1)); [ $((i % 24)) -eq 0 ] && wait; done; wait; echo J6NC_DONE
