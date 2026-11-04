#!/bin/bash
cd /home/user/work
for m in va d6; do for s in 0 1 2 3 4 5 6 7; do MODE=$m BETA=12 BUA=0.45 K=96 KS=0.7 SEED=$s NT=2 python3 /home/user/work/j6w_cl.py 2>&1 | grep -E "saved|Error|Trace|kappa" | sed "s/^/$m s$s /"; done; done
echo J6W_DONE
