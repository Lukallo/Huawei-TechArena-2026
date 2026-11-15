#!/bin/bash
cd /home/user/ta/night-mithil/phase2/loop/night-mithil/r7/shortfixed
export OMP_NUM_THREADS=4 N_THREADS=4
for a in "A 0" "B 1" "A 1" "B 0 --control" "A 0 --control"; do
  set -- $a; n="run_${1}_s${2}${3:+_ctl}.out"
  python /home/user/ta/r3check/mt.py python sf.py $a > $n 2>&1
done
touch REST_DONE
