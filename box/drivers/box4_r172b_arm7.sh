#!/bin/bash
# box4 R172b A1 ARM, leg 7 (ev, C7): twin r172fix_c7_s6 (308acf7d) K24 TRAIN_ONLY final_ cache from box1 (manifest 4982a96c; 3 parts,
# Xtr bytes a7b14ff1 asserted at reassembly; cols == real k24 final_cols; targets < C7; dummy eval.npz per box6_r172_fmt.py) ->
# twin EXPO_TR (box4_twin_mxin.py LEG=7 PRE=final_) -> pretrain EPOCHS=2 per seed -> the member's SHIPPED final command via fableB_mnlx_pt.py
# + INIT_STATE / INIT_META, TAG=box4_mnlx_g6_pt; same N_THREADS 12 / inputs / env as the ev paired control (box4_r172b_ctl.sh).
cd /home/dcvetkovic/work/perftest/Huawei-TechArena-2026; . .venv/bin/activate; set -e
D=box/work/k24; W=box/work/box4; TW=box/work/r172b/tw7; TAG=box4_mnlx_g6_pt
echo "=== R172b arm leg 7 start $(date -u +%T)"
[ -s $TW/mx_g6_twin_ftr.npy ] || TWD=$TW TWC=$TW PRE=final_ LEG=7 REAL_EXPO=$D/expo_final.npz REAL_G6=box/work/box4_g6x_final.npz OUT=$TW/mx_g6_twin_ftr.npy N_THREADS=12 \
  python box/box4_twin_mxin.py > box/logs/r172b_arm7_mxin.log 2>&1
tail -1 box/logs/r172b_arm7_mxin.log; md5sum $TW/mx_g6_twin_ftr.npy
for s in 0 1 2 3; do
  [ -s $TW/pt_state_s$s.pt ] || EPOCHS=2 SAVE_STATE=$TW/pt_state_s$s.pt REAL_COLS=$D/final_cols.txt EXPO_TR=$TW/mx_g6_twin_ftr.npy LOSS=mnl SEED=$s TAG=${TAG}_pre \
    DATA_DIR=$TW CACHE_PRE=final_ N_THREADS=12 NO_LGB_PRINT=1 python box/fableB_mnlx_pt.py pretrain > box/logs/r172b_arm7_pre_s$s.log 2>&1 &
done; wait
md5sum $TW/pt_state_s*.pt; echo "=== pretrain done $(date -u +%T)"
for s in 0 1 2 3; do
  EXPO_TR=$W/mx_g6_ftr.npy EXPO_EV=$W/mx_g6_fev.npy LOSS=mnl SEED=$s TAG=$TAG DATA_DIR=$D FINAL_K=24 N_THREADS=12 \
    INIT_STATE=$TW/pt_state_s$s.pt INIT_META="box/work/r172b/tw7 (r172fix_c7_s6) cut 1737936000 EPOCHS_PRE 2" \
    python box/fableB_mnlx_pt.py final > box/logs/r172b_arm7_ev_s$s.log 2>&1 &
done; wait
echo "R172B_ARM7_DONE $(date -u +%T)"
