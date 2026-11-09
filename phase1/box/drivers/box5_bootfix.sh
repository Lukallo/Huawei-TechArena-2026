#!/usr/bin/env bash
# Per-half bootstrap recheck (box5 08:2x flag): R152's four A/B reads (swap cand + keepf24, blend5 + single) and the L1 d6 read, BOOTMODE=perhalf.
set -uo pipefail; cd "$(dirname "$0")/../.."; . .venv/bin/activate; M=../box5_dl/d6; C=$M/clean; W=box/work/box5_r152
BOOTMODE=perhalf python -u box/box5_L1_d6read.py $M/box4_L1_d6.npy > box/logs/box5_bootfix_L1.log 2>&1 &
for B in blend5 single; do BF=$([ $B = single ] && echo $W/box5_d6_base_va.npy || echo $W/box5_d6_blend5_va.npy)
  for V in cand keepf24; do F1=$([ $V = cand ] && echo "jb015bu03:$M/magpie_d6_jb015bu03.npy:event" || echo "f24b:$M/magpie_d6_f24.npy:event"); A1=$([ $V = cand ] && echo f24 || echo f24a)
    BOOTMODE=perhalf BASEF=$BF SETA=$A1,r102a,w6ba GSTEP=0.01 GMAX=0.4 SWEEPS=2 REMOVE=none python -u box/box5_r152_joint.py \
      "$A1:$M/magpie_d6_f24.npy:event" "r102a:$M/magpie_d6_r102.npy:event" "w6ba:$M/wolf_w6b_d6.npy:event" \
      "$F1" "r102b:$M/magpie_d6_r102.npy:event" "w6bb:$M/wolf_w6b_d6.npy:event" \
      "gA5:$C/box1c_gA5comp_d6.npy:within:mult" "tb14max:$M/box2_tb14max_d6.npy:event" "ilimpictrW:$C/box1c_gA_i_limp_x_i_ctr_W_d6.npy:within" "anti10:$C/box1c_anti10_add_d6.npy:event" \
      "cdm:$M/jules_cdm_meansim_d6.npy:within" > box/logs/box5_bootfix_r152_${V}_$B.log 2>&1 &
  done
done; wait; echo "bootfix done $(date -u +%T)"
