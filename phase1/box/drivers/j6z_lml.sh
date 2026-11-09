#!/usr/bin/env bash
cd /home/dcvetkovic/work/nesto/Huawei-TechArena-2026
export DATA=data JOINT_VA=box/work/wolfin/up/wolfin_joint_b14_c4.npz JOINT_EV=box/work/wolfin/up/wolfin_joint_ev_b14_c7.npz POOL=adx/pool_rg/pool_r6_rg.npz D6ROWS=box/work/bu08/magpie_d6_rows.npy OUTD=box/work/j6b1/clxz BETA=12 BUA=0.45 K=192 KS=0.7 W_NC=0 NT=8
mkdir -p $OUTD
for t in 0.25 0.4 0.6; do TAU=$t MODE=va SEED=0 .venv/bin/python -u box/work/j6b1/jules_clx.py > box/logs/j6z_lml_tau$t.log 2>&1 & done; wait
grep -h "lml_rel" box/logs/j6z_lml_tau*.log; echo J6Z_LML_DONE
