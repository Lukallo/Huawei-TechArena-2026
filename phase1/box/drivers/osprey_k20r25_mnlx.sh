#!/usr/bin/env bash
# osprey: R25 twin of box6_mnlx_g6k20s23 (J23 K20 G6 MNL exposure net, seeds 2,3) on box6's K20 R25 val cache, after osprey_k20r25.sh's J26 nets.
set -uo pipefail
cd "$(dirname "$0")/../.."; . .venv/bin/activate; W=box/work/i2c20_r25g; G=box/work/box6_j23_k20; PK=box/drivers/box6_peak.py; L=box/logs
until grep -q J26K20R25_VAL_DONE box/logs/osprey_k20r25.out; do pgrep -f "osprey_k20r25[.]sh" >/dev/null || { echo "k20r25 chain not running"; exit 1; }; sleep 60; done
net() { s=$1; [ -f $W/v_osp_mnlxg6k20r25_va_seed$s.npy ] || EXPO_TR=$G/mx_g6_tr.npy EXPO_VA=$G/mx_g6_va.npy LOSS=mnl SEED=$s TAG=osp_mnlxg6k20r25 DATA_DIR=$W CACHE_PRE=v_ \
    N_THREADS=24 python $PK python box/box3_mnlx.py val > $L/osp_mnlxg6k20r25_s$s.log 2>&1; grep -h SlateNet $L/osp_mnlxg6k20r25_s$s.log; }
net 2 & net 3 & wait
python - <<'P'
import numpy as np; from scipy.stats import rankdata
W = "box/work/i2c20_r25g/"; a, b = (np.load(W + f"v_osp_mnlxg6k20r25_va_seed{s}.npy") for s in (2, 3))
np.save("../box6_tmp/r10/box6_mnlx_g6k20r25s23_va.npy", (rankdata(a) + rankdata(b)) / (2 * len(a)))
P
cp box/work/k20/v_Rva.npy ../box6_tmp/r10/box6_mnlx_g6k20r25s23_Rva.npy
python box/pretest.py --name box6_mnlx_g6k20r25s23_c10b4 --val ../box6_tmp/r10/box6_mnlx_g6k20r25s23_va.npy --val-rows box/work/k20/v_Rva.npy --base ../box6_dl/box2_combo10bag4_va.npy 2>&1 | grep -E "^PRETEST|alone"
for f in box6_mnlx_g6k20r25s23_va box6_mnlx_g6k20r25s23_Rva; do python box/ghrel.py upload box-results ../box6_tmp/r10/$f.npy; done
echo MNLXK20R25_DONE
