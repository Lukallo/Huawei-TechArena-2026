#!/bin/bash
cd /home/dcvetkovic/work/perftest/Huawei-TechArena-2026; . .venv/bin/activate
until grep -q J6X_BUILT box/logs/box4_j6x_driver.log; do sleep 20; done
python box/box4_j6x_finalise.py
for a in b14 r25 avg; do
  echo "===== ARM $a"
  CVA=box/work/j6x/box4_j6x_${a}_va.npy CD6=box/work/j6x/box4_j6x_${a}_d6.npy GMIN=-0.02 GMAX=0.08 GSTEP=0.0025 python -u box/box4_offset2p_gate.py 2>&1 | grep -v Warning
done
echo J6X_GATES_DONE
