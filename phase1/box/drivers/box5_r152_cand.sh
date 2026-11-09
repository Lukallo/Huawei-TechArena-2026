#!/usr/bin/env bash
# R152 on the 03:34 candidate (D6SAFE + anti10 + cdm), once box1's CLEAN (deduped, POOL=cut) d6 columns are in ../box5_dl/d6/clean/.
# A = f24 + R102 + W6b  vs  B = jb015bu03 + R102 + W6b + gA5 + t_b14_max + ilimp x ictr [W] + anti10 + cdm, both day-6 bases,
# remove-one for every B component except the shared R102 / W6b. Usage: GA5=<file> ILIMP=<file> ANTI=<file> bash box/drivers/box5_r152_cand.sh
set -uo pipefail; cd "$(dirname "$0")/../.."; . .venv/bin/activate; M=../box5_dl/d6; W=box/work/box5_r152
for B in blend5 single; do BF=$([ $B = single ] && echo $W/box5_d6_base_va.npy || echo $W/box5_d6_blend5_va.npy)
  BASEF=$BF SETA=f24,r102a,w6ba GSTEP=0.01 GMAX=0.4 SWEEPS=2 REMOVE=jb015bu03,gA5,tb14max,ilimpictrW,anti10,cdm python -u box/box5_r152_joint.py \
    "f24:$M/magpie_d6_f24.npy:event" "r102a:$M/magpie_d6_r102.npy:event" "w6ba:$M/wolf_w6b_d6.npy:event" \
    "jb015bu03:$M/magpie_d6_jb015bu03.npy:event" "r102b:$M/magpie_d6_r102.npy:event" "w6bb:$M/wolf_w6b_d6.npy:event" \
    "gA5:$GA5:within:mult" "tb14max:$M/box2_tb14max_d6.npy:event" "ilimpictrW:$ILIMP:within" "anti10:$ANTI:event" \
    "cdm:$M/jules_cdm_meansim_d6.npy:within" > box/logs/box5_r152_cand_$B.log 2>&1 &
done; wait; echo "R152 cand done $(date -u +%T)"
