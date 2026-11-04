#!/bin/bash
# R166: W6b at each rg frame cut Ck (k = 1..6), frame rows = all train events in [Ck, Ck + 1 d); start V < Ck
cd /home/user/work
B=/home/user/Huawei-TechArena-2026/docs/LOOP_wolf/diag
for k in 1 2 3 4 5 6; do
  C=$((1737331200 + k * 86400))
  if [ $k -le 3 ]; then J=/home/user/work/vavg/sphfit_c${C}_k24_r10.npy; else J=/home/user/work/wolfin/wolfin_joint_b14_c4.npz; fi
  for s in 0 1; do
    MODE=rows CUTDAY=$k ROWS=/home/user/work/frames/frame_c${k}_rows.npy JOINT=$J BL=5 SA=0.5 SEED=$s JSFX=_fr$k SFX=_fr${k}_s$s NT=3 python3 $B/wolf_logitpp.py 2>&1 | grep -E "saved|Error|Trace|assert" | sed "s/^/k$k s$s /"
  done
  (cd w6 && python3 $B/wolf_avg.py /home/user/work/out/wolf_w6b_frame_c$k.npy w6_raw_bl5_sa0.5_fr${k}_s0_rows$k.npz.npy w6_raw_bl5_sa0.5_fr${k}_s1_rows$k.npz.npy)
done
echo FRAMES_DONE
