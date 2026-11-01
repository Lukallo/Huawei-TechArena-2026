#!/usr/bin/env bash
# loop-wasabi Track B, W1: exposure-aware sphere fit on real data at C4 (full + split halves)
cd /c/Users/shaur/Documents/Huawei_hackathon/wasabi
. tools/loop/wasabi_ramgate.sh
P=/c/Python314/python.exe
for A in expo_ev base expo_fix expo_learn expo_ev_learn; do
  run wasabi_w1_full_$A logs_wasabi/w1_full_$A.log 2.0 WORLD=real ARM=$A N_THREADS=8 $P wasabi_w1_fit.py
done
for h in 0 1; do for A in base expo_fix expo_ev; do
  run wasabi_w1_h${h}_$A logs_wasabi/w1_h${h}_$A.log 2.0 WORLD=real ARM=$A HALF=$h N_THREADS=8 $P wasabi_w1_fit.py
done; done
echo "$(date +%T) driverB1 finished"
