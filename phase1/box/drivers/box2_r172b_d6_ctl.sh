#!/usr/bin/env bash
# box2 R172b A1 d6 leg, PAIRED CONTROL: box4's shipped d6 command (box4 15:54) verbatim through box/fableB_mnlx_pt.py, INIT_STATE unset,
# seeds 0-3, N_THREADS 14 (= the shipped d6 value; the arm uses the same), inputs = box4's d6 MNL inputs (940a2d50 / 04921b54, md5-asserted),
# K24 cache box/work/k24 d6_ (d6_Rtr 6bb45ae5 / d6_Rva dec258b6 == box4's). Output box/work/k24/d6_box4_mnlx_g6_d6_ctl_va_seed{s}.npy
set -e; cd "$(dirname "$0")/../.."; . .venv/bin/activate
I=box/work/box2_r172b/box4in; D=box/work/k24
md5sum $I/box4_mx_g6_d6_tr.npy | grep -q ^940a2d50 && md5sum $I/box4_mx_g6_d6_va.npy | grep -q ^04921b54 || { echo "input md5 mismatch"; exit 1; }
md5sum $D/d6_Rtr.npy | grep -q ^6bb45ae5 && md5sum $D/d6_Rva.npy | grep -q ^dec258b6 || { echo "cache rows mismatch"; exit 1; }
unset INIT_STATE SAVE_STATE
for s in 0 1 2 3; do
  EXPO_TR=$I/box4_mx_g6_d6_tr.npy EXPO_VA=$I/box4_mx_g6_d6_va.npy LOSS=mnl SEED=$s TAG=box4_mnlx_g6_d6_ctl DATA_DIR=$D CACHE_PRE=d6_ N_THREADS=14 \
    python box/fableB_mnlx_pt.py val > box/logs/box2_r172b_d6_ctl_s$s.log 2>&1 &
done; wait; echo "R172B_D6_CTL_DONE $(date -u +%T)"
