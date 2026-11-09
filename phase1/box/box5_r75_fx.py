#!/usr/bin/env python3
"""R75 (box5): assemble one FX npz (box3_g5_extra layout) for box/box5_r75_union.py from column blocks on the K24 cache rows.
Each block: Ftr / Ate on the cache rows (asserted when the npz carries Rtr / Rte). L14 per-day dir is joined as box/box4_j26_inputs.py.
  MODE=val BLOCKS=g6,drift,cold[,l14,expob,j40d,r71] OUT=box/work/box5_r75/fx0_val.npz python box/box5_r75_fx.py
"""
import os
import numpy as np

MODE, OUT = os.environ["MODE"], os.environ["OUT"]; BL = os.environ["BLOCKS"].split(",")
DIR = "box/work/k24"; W = "box/work/box5_r75"; T0, DAY = 1737331200, 86400
NTR, TEST_DAY = (3, 4) if MODE == "val" else (6, 7); pre = "v_" if MODE == "val" else "final_"
Rtr = np.load(f"{DIR}/{pre}Rtr.npy").astype(np.int64); Rte = np.load(f"{DIR}/{'v_Rva' if MODE == 'val' else 'final_Rev'}.npy").astype(np.int64)
SRC = {"g6": f"box/work/box5_g6x_{MODE}.npz", "drift": f"{W}/dl/r55_drift_{MODE}.npz", "cold": f"../box5_dl/r58/r58_cold_{MODE}.npz",
       "expob": f"{W}/expoB_{MODE}.npz", "j40d": f"{W}/j40d/j40d_{MODE}.npz", "r71": f"{W}/dl/r71_{MODE}.npz"}
ptr, pte, names = [], [], []
for b in BL:
    if b == "l14":
        T = np.load("data/train.npz"); ets = T["e_ts"][T["r_ev"]][Rtr]
        blk = np.zeros(len(Rtr), int)
        for i, s in enumerate(np.r_[0, np.flatnonzero(np.diff(ets) < 0) + 1]):
            blk[s:] = i + 1

        def one(day, keys):
            z = np.load(f"{W}/l14/mg_head_l14_{MODE}_c{day}.npz")
            assert int(z["cut"]) == T0 + day * DAY and str(z["mode"]) == MODE and str(z["lin"]) == "l14" and not int(z["smoke"]), day
            r = z["rows"].astype(np.int64); o = np.argsort(r); p = np.minimum(np.searchsorted(r[o], keys), len(r) - 1)
            assert (r[o][p] == keys).all() and len(r) == len(keys), f"L14 day {day}: incomplete join"
            return np.asarray(z["X"])[o[p]].astype(np.float32), [f"l14_{x}" for x in z["names"]]
        Ltr = None
        for d in range(1, NTR + 1):
            m = np.flatnonzero(blk == d); X, nm = one(d, Rtr[m])
            if Ltr is None:
                Ltr = np.zeros((len(Rtr), X.shape[1]), np.float32)
            Ltr[m] = X
        Lte, nm = one(TEST_DAY, Rte); ptr.append(Ltr); pte.append(Lte); names += nm
        continue
    z = np.load(SRC[b])
    if "Rtr" in z.files:
        assert np.array_equal(z["Rtr"], Rtr) and np.array_equal(z["Rte"], Rte), f"{b}: rows != K24 cache rows"
    assert len(z["Ftr"]) == len(Rtr) and len(z["Ate"]) == len(Rte), f"{b}: lengths"
    nm = [f"{b}_{n}" for n in z["names"]] if "names" in z.files else [f"{b}_{i}" for i in range(z["Ftr"].shape[1])]
    ptr.append(np.asarray(z["Ftr"], np.float32)); pte.append(np.asarray(z["Ate"], np.float32)); names += nm
Ftr = np.hstack(ptr); Ate = np.hstack(pte)
bad = int((~np.isfinite(Ftr)).sum()) + int((~np.isfinite(Ate)).sum())   # LightGBM handles NaN natively; inf -> NaN
Ftr[np.isinf(Ftr)] = np.nan; Ate[np.isinf(Ate)] = np.nan
np.savez(OUT, Ftr=Ftr, Ate=Ate, names=np.array(names), Rtr=Rtr, Rte=Rte, mode=MODE)
print(f"FX_OK {MODE} {BL}: {Ftr.shape[1]} cols, train {Ftr.shape}, test {Ate.shape}, non-finite {bad:,} -> {OUT}", flush=True)
