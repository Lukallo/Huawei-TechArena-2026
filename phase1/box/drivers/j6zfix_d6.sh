#!/usr/bin/env bash
# box1: J6 d6 arm (b) = va (C4) evidence-z constants applied at C6 (mean 2.592, sd 0.919 of log1p(nobs) over all users at C4), 16 seeds
cd /home/dcvetkovic/work/nesto/Huawei-TechArena-2026
export DATA=data JOINT_VA=box/work/wolfin/up/wolfin_joint_b14_c4.npz JOINT_EV=box/work/wolfin/up/wolfin_joint_ev_b14_c7.npz POOL=adx/pool_rg/pool_r6_rg.npz D6ROWS=box/work/bu08/magpie_d6_rows.npy OUTD=box/work/j6b1/zfix BETA=12 BUA=0.45 K=96 KS=0.7 W_NC=0 TAU=0 NT=4 TAGP=zfixva_
mkdir -p $OUTD
for s in $(seq 0 15); do ZMEAN=2.592193 ZSD=0.919190 MODE=d6 SEED=$s .venv/bin/python -u box/box1_j6_zfix.py > box/logs/j6zfix_d6_s$s.log 2>&1 & done; wait; echo J6ZFIX_D6_DONE
