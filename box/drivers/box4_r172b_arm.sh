#!/bin/bash
# box4 R172b A1 ARM, leg 4 (va, C4) per marla 15:52 prereg: twin r172fix_c4_s6 (0c647861) K24 TRAIN_ONLY cache from box1 (manifest da925055,
# Xtr bytes d0d67246 asserted, dummy eval.npz per box6_r172_fmt.py) ->
#  (1) twin EXPO_TR = box/box4_twin_mxin.py (family.py expo + box3_g5_extra G6 on the twin; self-tested 3ede0a25)
#  (2) PRETRAIN per seed: EPOCHS=2, REAL_COLS = real k24 v_cols.txt, twin cut asserted from r6_twin3.json, SAVE_STATE
#  (3) FINE-TUNE = the member's SHIPPED val command verbatim via fableB_mnlx_pt.py + INIT_STATE / INIT_META, TAG=box4_mnlx_g6_pt,
#      same N_THREADS 12 / box / env / inputs as the paired control (box4_r172b_ctl.sh).
cd /home/dcvetkovic/work/perftest/Huawei-TechArena-2026; . .venv/bin/activate; set -e
D=box/work/k24; W=box/work/box4; TW=box/work/r172b/tw4; TAG=box4_mnlx_g6_pt
echo "=== R172b arm leg 4 start $(date -u +%T)"
[ -s $TW/mx_g6_twin_tr.npy ] || TWD=$TW TWC=$TW PRE=v_ LEG=4 REAL_EXPO=$D/expo_val.npz REAL_G6=box/work/box4_g6x_val.npz OUT=$TW/mx_g6_twin_tr.npy N_THREADS=12 \
  python box/box4_twin_mxin.py > box/logs/r172b_arm4_mxin.log 2>&1
tail -1 box/logs/r172b_arm4_mxin.log; md5sum $TW/mx_g6_twin_tr.npy
for s in 0 1 2 3; do
  [ -s $TW/pt_state_s$s.pt ] || EPOCHS=2 SAVE_STATE=$TW/pt_state_s$s.pt REAL_COLS=$D/v_cols.txt EXPO_TR=$TW/mx_g6_twin_tr.npy LOSS=mnl SEED=$s TAG=${TAG}_pre \
    DATA_DIR=$TW CACHE_PRE=v_ N_THREADS=12 NO_LGB_PRINT=1 python box/fableB_mnlx_pt.py pretrain > box/logs/r172b_arm4_pre_s$s.log 2>&1 &
done; wait
md5sum $TW/pt_state_s*.pt; echo "=== pretrain done $(date -u +%T)"
for s in 0 1 2 3; do
  EXPO_TR=$W/mx_g6_tr.npy EXPO_VA=$W/mx_g6_va.npy LOSS=mnl SEED=$s TAG=$TAG DATA_DIR=$D CACHE_PRE=v_ N_THREADS=12 \
    INIT_STATE=$TW/pt_state_s$s.pt INIT_META="box/work/r172b/tw4 (r172fix_c4_s6) cut 1737676800 EPOCHS_PRE 2" \
    python box/fableB_mnlx_pt.py val > box/logs/r172b_arm4_va_s$s.log 2>&1 &
done; wait
echo "R172B_ARM4_DONE $(date -u +%T)"
