#!/bin/bash
# box4 R172b A1 (marla 15:52 prereg / 15:53 split): PAIRED CONTROLS for box4_mnlx_g6s23s4's va (C4) and ev (C7) legs = the member's SHIPPED val / final
# commands verbatim (box/drivers/box4_mnlg6b.sh / box4_mnlg6s4.sh), seeds 0-3, with python box/fableB_mnlx_pt.py (cf922aaa) in place of box3_mnlx.py,
# INIT_STATE UNSET, TAG=box4_mnlx_g6_ctl. N_THREADS 12 (8 runs in parallel on 96 cores; shipped used 22: thread count only).
cd /home/dcvetkovic/work/perftest/Huawei-TechArena-2026; . .venv/bin/activate
D=box/work/k24; W=box/work/box4; TAG=box4_mnlx_g6_ctl
for s in 0 1 2 3; do
  EXPO_TR=$W/mx_g6_tr.npy EXPO_VA=$W/mx_g6_va.npy LOSS=mnl SEED=$s TAG=$TAG DATA_DIR=$D CACHE_PRE=v_ N_THREADS=12 python box/fableB_mnlx_pt.py val > box/logs/r172b_ctl_va_s$s.log 2>&1 &
  EXPO_TR=$W/mx_g6_ftr.npy EXPO_EV=$W/mx_g6_fev.npy LOSS=mnl SEED=$s TAG=$TAG DATA_DIR=$D FINAL_K=24 N_THREADS=12 python box/fableB_mnlx_pt.py final > box/logs/r172b_ctl_ev_s$s.log 2>&1 &
done; wait; echo R172B_CTL_DONE $(date -u +%H:%M)
