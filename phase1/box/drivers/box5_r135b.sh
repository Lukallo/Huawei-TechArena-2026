#!/usr/bin/env bash
# S3 for R135: R95 seeds 6, 7 (val + final), 8-seed rank bag, swap gate vs P4's 2-seed on the P2 base; upload box5_r95clogit8_*.
set -uo pipefail; cd "$(dirname "$0")/../.."; . .venv/bin/activate; O=box/work/box5_r95; U=box/work/box5_upload; say() { echo "$(date -u '+%F %T') UTC $*"; }
for s in 6 7; do [ -f $O/box5_r95clogit_s${s}_va.npy ] || MODE=val SEED=$s FR=../box5_dl/r84r/x OUT=$O NT=46 NMAX=600 python -u box/box5_r95_clogit.py > box/logs/box5_r95_val_s$s.log 2>&1 & done; wait
for s in 6 7; do [ -f $O/box5_r95clogit_s${s}_ev.npy ] || MODE=final SEED=$s FR=../box5_dl/r84s OUT=$O NT=46 python -u box/box5_r95_clogit.py > box/logs/box5_r95_final_s$s.log 2>&1 & done; wait
grep -h 'VAL R95' box/logs/box5_r95_val_s6.log box/logs/box5_r95_val_s7.log
python - <<'PY'
import numpy as np
from scipy.stats import rankdata
O = "box/work/box5_r95/"; U = "box/work/box5_upload/"; P = np.load("adx/pool_rg/pool_r6_rg.npz"); E = np.load("data/eval.npz")
for side in ("va", "ev"):
    xs = [rankdata(np.load(O + f"box5_r95clogit_s{s}_{side}.npy")) for s in range(8)]; v = sum(xs) / (8 * len(xs[0])); np.save(U + f"box5_r95clogit8_{side}.npy", v)
    print(side, "8-seed corr min", round(np.corrcoef(xs)[np.tril_indices(8, -1)].min(), 4), flush=True)
np.save(U + "box5_r95clogit8_Rva.npy", P["va_rowidx"]); np.save(U + "box5_r95clogit8_Rev.npy", np.arange(len(E["r_ev"])))
PY
python -u box/box5_r135_swap.py $O/box5_r95clogit_va.npy $U/box5_r95clogit8_va.npy
cd $U; for f in va Rva ev Rev; do python ../../ghrel.py upload box-results box5_r95clogit8_$f.npy >/dev/null 2>&1 || { sleep 3; python ../../ghrel.py upload box-results box5_r95clogit8_$f.npy >/dev/null || say "upload $f FAILED"; }; done
md5sum box5_r95clogit8_va.npy box5_r95clogit8_ev.npy; say "R135b done"
