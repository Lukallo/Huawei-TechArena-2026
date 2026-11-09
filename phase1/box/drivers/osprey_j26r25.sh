#!/usr/bin/env bash
# osprey: J26-K24 net on the R25 cache (laptop 10:15). Waits for osprey_r25.sh, builds the R25 val cache via box6_item2cols (POST=0),
# then J26 val nets seeds 0-3 (same arm-a inputs), 2-/4-seed rank avgs, pretest over combo10bag4, upload box6_j26k24r25{,s4}_va + _Rva.
set -uo pipefail
cd "$(dirname "$0")/../.."; . .venv/bin/activate; O=box/work/osp_r10; PK=box/drivers/box6_peak.py; L=box/logs
until grep -q R25_DONE box/logs/osprey_r25.out; do sleep 30; done
[ $(ls box/work/k24/sphfit_c*_k24_r25g.npy | wc -l) -ge 4 ] || { echo "R25 vectors missing"; exit 1; }
POST=0 G6X=$O/g6x_val.npz BASEC=../box6_dl/box2_combo10bag4_va.npy bash box/drivers/box6_item2cols.sh _r25g > $L/osp_r25g_i2c.out 2>&1
C=box/work/i2c_r25g; cmp -s $C/v_Rva.npy box/work/k24/v_Rva.npy || { echo "val rows differ"; exit 1; }
net() { s=$1; [ -f $C/v_osp_j26r25_va_seed$s.npy ] || EXPO_TR=$O/mx_a_tr.npy EXPO_VA=$O/mx_a_va.npy LOSS=mnl SEED=$s TAG=osp_j26r25 DATA_DIR=$C CACHE_PRE=v_ \
    N_THREADS=20 python $PK python box/box3_mnlx.py val > $L/osp_j26r25_s$s.log 2>&1; grep -h SlateNet $L/osp_j26r25_s$s.log; }
net 0 & net 1 & net 2 & net 3 & wait
python - <<'P'
import numpy as np; from scipy.stats import rankdata
C = "box/work/i2c_r25g/"; v = [np.load(C + f"v_osp_j26r25_va_seed{s}.npy") for s in range(4)]
np.save("../box6_tmp/r10/box6_j26k24r25_va.npy", (rankdata(v[0]) + rankdata(v[1])) / (2 * len(v[0])))
np.save("../box6_tmp/r10/box6_j26k24r25s4_va.npy", sum(rankdata(x) for x in v) / (4 * len(v[0])))
P
cp box/work/k24/v_Rva.npy ../box6_tmp/r10/box6_j26k24r25_Rva.npy
for n in box6_j26k24r25 box6_j26k24r25s4; do python box/pretest.py --name ${n}_c10b4 --val ../box6_tmp/r10/${n}_va.npy --val-rows box/work/k24/v_Rva.npy --base ../box6_dl/box2_combo10bag4_va.npy 2>&1 | grep -E "^PRETEST|alone"; done
for f in box6_j26k24r25_va box6_j26k24r25s4_va box6_j26k24r25_Rva; do python box/ghrel.py upload box-results ../box6_tmp/r10/$f.npy; done
echo "family on R25 (box6 cross-check): $(cat box/logs/i2c_r25g.summary 2>/dev/null | tr '\n' ' ')"
echo J26R25_VAL_DONE
