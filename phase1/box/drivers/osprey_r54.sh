#!/usr/bin/env bash
# osprey R54: per-user temperature gate in the J26 MNL net (box/osprey_mnlx_gate.py), A/B on box6's R18g K24 cache vs the identical
# ungated J26 (box6_j26k24r18gs4, same inputs + cache + seeds). Gate cols = box4's R55 file cols 0-3 (g_nu, g_drift, g_thin, g_ni).
set -uo pipefail
cd "$(dirname "$0")/../.."; . .venv/bin/activate
O=box/work/osp_r10; C=box/work/i2c_r18g; G=box/work/r55; X=box/work/osp_r54; L=box/logs; PK=box/drivers/box6_peak.py; mkdir -p $X
say() { echo "[$(date -u +%H:%M:%S)] $*"; }
python - <<'P' || exit 1
import numpy as np
O, C, G, X = "box/work/osp_r10/", "box/work/i2c_r18g/", "box/work/r55/", "box/work/osp_r54/"
z = np.load(G + "r55_drift_val.npz"); assert [str(n) for n in z["names"]][:4] == ["g_nu", "g_drift", "g_thin", "g_ni"], z["names"]
assert np.array_equal(z["Rtr"], np.load(C + "v_Rtr.npy")) and np.array_equal(z["Rte"], np.load(C + "v_Rva.npy")), "row mismatch"
for a, F in (("tr", z["Ftr"]), ("va", z["Ate"])):
    M = np.load(O + f"mx_a_{a}.npy"); assert len(M) == len(F); assert np.isfinite(F).all()
    np.save(X + f"mx_g_{a}.npy", np.hstack([M, F[:, :4]]).astype(np.float32)); print(a, M.shape, "->", M.shape[1] + 4)
P
say "inputs ok"
until grep -q J26R18_FINAL_DONE $L/osprey_j26r18_final.out; do pgrep -f "osprey_j26r18_final[.]sh" >/dev/null || break; sleep 60; done
net() { s=$1; [ -f $C/v_osp_r54_va_seed$s.npy ] || EXPO_TR=$X/mx_g_tr.npy EXPO_VA=$X/mx_g_va.npy LOSS=mnl SEED=$s TAG=osp_r54 DATA_DIR=$C CACHE_PRE=v_ \
    N_THREADS=20 python $PK python box/osprey_mnlx_gate.py val > $L/osp_r54_s$s.log 2>&1; grep -h SlateNet $L/osp_r54_s$s.log | tail -n 1; }
net 0 & net 1 & net 2 & net 3 & wait
python - <<'P'
import numpy as np; from scipy.stats import rankdata
C = "box/work/i2c_r18g/"; v = [np.load(C + f"v_osp_r54_va_seed{s}.npy") for s in range(4)]
np.save("../box6_tmp/r10/box6_r54g_s4_va.npy", sum(rankdata(x) for x in v) / (4 * len(v[0])))
P
R=$C/v_Rva.npy; cp $R ../box6_tmp/r10/box6_r54g_s4_Rva.npy
say "R54 gated alone / gate:"; python box/gate.py --name osp_r54g_s4 --val ../box6_tmp/r10/box6_r54g_s4_va.npy --val-rows $R 2>&1 | grep -E "^GATE|alone"
python box/pretest.py --name osp_r54g_s4_c10b4 --val ../box6_tmp/r10/box6_r54g_s4_va.npy --val-rows $R --base ../box6_dl/box2_combo10bag4_va.npy 2>&1 | grep -E "^PRETEST|alone"
say "control (ungated, same cache): box6_j26k24r18gs4"; python box/pretest.py --name osp_r54ctl_c10b4 --val ../box6_tmp/r10/box6_j26k24r18gs4_va.npy --val-rows $R --base ../box6_dl/box2_combo10bag4_va.npy 2>&1 | grep -E "^PRETEST|alone"
for f in box6_r54g_s4_va box6_r54g_s4_Rva; do python box/ghrel.py upload box-results ../box6_tmp/r10/$f.npy; done
say R54_VAL_DONE
