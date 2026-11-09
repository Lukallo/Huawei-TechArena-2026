#!/usr/bin/env bash
# R95 6-seed bag in RAW log-odds space (Marsellus 23:55): val seeds 4,5 + finals for seeds 2-5 (seeds 0,1 exist), then
# f = log p_i - log(1 - sum_event p) per seed, mean over the 6 seeds -> box5_r95raw6_{va,Rva,ev,Rev}.npy, uploaded + verified.
set -uo pipefail; cd "$(dirname "$0")/../.."; . .venv/bin/activate; O=box/work/box5_r95; say() { echo "$(date -u '+%F %T') UTC $*"; }
for s in 4 5; do [ -f $O/box5_r95clogit_s${s}_va.npy ] || MODE=val SEED=$s FR=../box5_dl/r84r/x OUT=$O NT=24 NMAX=600 python -u box/box5_r95_clogit.py > box/logs/box5_r95_val_s$s.log 2>&1 & done
for s in 2 3; do [ -f $O/box5_r95clogit_s${s}_ev.npy ] || MODE=final SEED=$s FR=../box5_dl/r84s OUT=$O NT=24 python -u box/box5_r95_clogit.py > box/logs/box5_r95_final_s$s.log 2>&1 & done; wait
for s in 4 5; do [ -f $O/box5_r95clogit_s${s}_ev.npy ] || MODE=final SEED=$s FR=../box5_dl/r84s OUT=$O NT=40 python -u box/box5_r95_clogit.py > box/logs/box5_r95_final_s$s.log 2>&1 & done; wait
for s in 0 1 2 3 4 5; do for x in va ev; do [ -f $O/box5_r95clogit_s${s}_$x.npy ] || { say "missing seed $s $x"; exit 1; }; done; done
grep -h 'VAL R95' box/logs/box5_r95_val_s4.log box/logs/box5_r95_val_s5.log
python - <<'PY'
import numpy as np
from sklearn.metrics import roc_auc_score
O = "box/work/box5_r95/"; T = np.load("data/train.npz"); E = np.load("data/eval.npz"); P = np.load("adx/pool_rg/pool_r6_rg.npz"); vri = P["va_rowidx"]
def raw(p, ev):
    _, g = np.unique(ev, return_inverse=True); s = np.bincount(g, weights=p); assert (s <= 1 + 1e-6).all()
    return np.log(np.clip(p, 1e-12, None)) - np.log(np.clip(1 - s[g], 1e-9, None))
for side, ev in (("va", T["r_ev"][vri]), ("ev", E["r_ev"])):
    fs = []
    for s in range(6):
        p = np.load(O + f"box5_r95clogit_s{s}_{side}.npy").astype(np.float64); f = raw(p, ev)
        if side == "va":
            miss = p == np.median(p); assert 60 <= miss.sum() <= 80, (s, int(miss.sum())); f[miss] = np.median(f[~miss])
        fs.append(f)
    f = np.mean(fs, 0); assert np.isfinite(f).all(); np.save(f"box/work/box5_upload/box5_r95raw6_{side}.npy", f.astype(np.float32))
    c = np.corrcoef(fs); print(f"  {side}: 6 seeds, corr min {c[np.tril_indices(6, -1)].min():.4f}, f mean {f.mean():.3f} sd {f.std():.3f}"
          + (f", AUC {roc_auc_score(P['y_va'], f):.5f}" if side == "va" else ""), flush=True)
np.save("box/work/box5_upload/box5_r95raw6_Rva.npy", vri); np.save("box/work/box5_upload/box5_r95raw6_Rev.npy", np.arange(len(E["r_ev"])))
PY
cd box/work/box5_upload; for f in va Rva ev Rev; do python ../../ghrel.py upload box-results box5_r95raw6_$f.npy >/dev/null 2>&1 || { sleep 3; python ../../ghrel.py upload box-results box5_r95raw6_$f.npy >/dev/null || { say "upload $f FAILED"; exit 1; }; }; done
md5sum box5_r95raw6_*.npy; say "R95 raw6 done"
