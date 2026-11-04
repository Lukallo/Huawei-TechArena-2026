#!/bin/bash
# box4 R165: wait for the 3 clogit val+d6 runs, then gate each (val r95-split on P5 + d6 r95-split), then launch the final (ev) fits.
cd /home/dcvetkovic/work/perftest/Huawei-TechArena-2026; . .venv/bin/activate
for t in k24_s0 f3pm_s0 k24_s1; do until grep -qE "R165_DONE|Traceback" box/logs/box4_r165_${t}_val.log; do sleep 30; done; done
grep -hE "VAL |D6 |Traceback|Assertion" box/logs/box4_r165_*_val.log
for t in k24_s0 f3pm_s0 k24_s1; do
  f=box/work/r165/box4_r165cl_${t}
  python - <<PY
import numpy as np
from scipy.special import ndtri
from scipy.stats import rankdata
p=np.load("$f"+"_va.npy").astype(float); z=ndtri(rankdata(p)/(len(p)+1)); z=(z-z.mean())/z.std(); m=np.repeat(z.reshape(-1,10).mean(1),10)
np.save("$f"+"_m_va.npy", m); np.save("$f"+"_d_va.npy", z-m)
PY
  M_VA=${f}_m_va.npy D_VA=${f}_d_va.npy NAME=r165_$t BASE=P5 SHIPVA=../box4_p5/chk_box2_PROBE_P5/box2_PROBE_P5_va.npy python -u box/box4_r115_gate.py 2>&1 | grep -vE "Warning|warn" | grep -E "r165|MEAN|WITHIN|SPLIT"
  P6=${f}_d6.npy python -u box/box4_r165_d6gate.py 2>&1 | grep -v Warning
done
echo R165_GATES_DONE
