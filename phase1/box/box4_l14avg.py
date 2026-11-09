"""box4 J10: average L14 b0 column files over three signed-ALS fits (K16 / K24 / K32, same b0 recipe otherwise).

Inputs: mg_head column files <src_K>/mg_head_l14_<mode>_c<d>.npz (mg_head.py STEP=cols LIN=l14), one dir per K.
Output: <out>/mg_head_l14_<mode>_c<d>.npz in the same format (lin l14), read by mg_head.py STEP=head LIN=l14 CD=<out>.
  - base = the K24 file (anchor; every non-averaged column comes from it unchanged),
  - cosf / dotf / hmean_cos and their slate-relative forms (_dmax _dmean _rk _sm _lse) = mean over the 3 fits,
  - each fit's raw cosf kept as extra columns l14_cosf_k16 / _k24 / _k32.
Procrustes alignment to K24 (spec) is a no-op for these columns: cos / dot are computed inside one fit (user and item
from the same fit), so a rotation of that fit's sphere leaves them unchanged. Vectors are never mixed across fits.
Rows / cutoff / mode / day asserted identical across the 3 files.
  python box/box4_l14avg.py MODE OUT K16DIR K24DIR K32DIR
"""
import os, sys
import numpy as np

mode, out, srcs = sys.argv[1], sys.argv[2], dict(zip(("k16", "k24", "k32"), sys.argv[3:6]))
assert mode in ("val", "final") and len(srcs) == 3
BASES = ("cosf", "dotf", "hmean_cos")
SUF = ("", "_dmax", "_dmean", "_rk", "_sm", "_lse")
AVG = {"l14_" + b + s for b in BASES for s in SUF}          # mg_head prefixes lineage columns
days = range(1, 5 if mode == "val" else 8)
os.makedirs(out, exist_ok=True)
cfgs = []
for d in days:
    Z = {}
    for k, dd in srcs.items():
        z = np.load(f"{dd}/mg_head_l14_{mode}_c{d}.npz")
        assert str(z["lin"]) == "l14" and str(z["mode"]) == mode and int(z["day"]) == d and not int(z["smoke"]), (k, d)
        Z[k] = dict(rows=z["rows"].astype(np.int64), X=np.asarray(z["X"]), names=[str(x) for x in z["names"]],
                    cut=int(z["cut"]), cfg=str(z["cfg"]))
    b = Z["k24"]
    for k in ("k16", "k32"):
        assert np.array_equal(Z[k]["rows"], b["rows"]) and Z[k]["cut"] == b["cut"], f"{k} day {d}: rows/cut differ"
        assert Z[k]["names"] == b["names"], f"{k} day {d}: column names differ"
        assert Z[k]["cfg"] != b["cfg"], f"{k} day {d}: same cfg as k24 (wrong K?)"
    nm = b["names"]; X = b["X"].astype(np.float32).copy()
    avg = [j for j, n in enumerate(nm) if n in AVG]
    assert {nm[j] for j in avg} >= {"l14_" + b for b in BASES}, "base columns missing"
    X[:, avg] = np.mean([Z[k]["X"][:, avg].astype(np.float64) for k in srcs], axis=0).astype(np.float32)
    ci = nm.index("l14_cosf")
    extra = np.column_stack([Z[k]["X"][:, ci] for k in srcs]).astype(np.float32)
    Xo = np.hstack([X, extra]); no = nm + [f"l14_cosf_{k}" for k in srcs]
    if d == 1:
        cc = np.corrcoef(extra.T)
        print(f"day 1 cosf corr k16/k24 {cc[0,1]:.4f} k24/k32 {cc[1,2]:.4f} k16/k32 {cc[0,2]:.4f}; averaged "
              f"{len(avg)} columns: {[nm[j] for j in avg]}", flush=True)
    cfg = "box4avg3[" + "|".join(f"{k}:{Z[k]['cfg']}" for k in srcs) + "]"
    cfgs.append(cfg)
    p = f"{out}/mg_head_l14_{mode}_c{d}.npz"
    np.savez(p + ".tmp.npz", rows=b["rows"], X=Xo, names=np.array(no), cut=np.int64(b["cut"]), mode=mode, day=d,
             lin="l14", cfg=cfg, smoke=0)
    os.replace(p + ".tmp.npz", p)
    print(f"saved {p}: {Xo.shape[0]:,} rows x {Xo.shape[1]} cols, non-finite {int((~np.isfinite(Xo)).sum())}", flush=True)
assert len(set(cfgs)) == 1
print(f"AVG_OK {mode}: {len(list(days))} days, cfg {cfgs[0]}")
