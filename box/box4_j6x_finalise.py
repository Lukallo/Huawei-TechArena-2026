#!/usr/bin/env python3
"""box4 J6x: per arm and side, average the 16 IS seeds' predictive shares (jclraw), column = std(within-event-demeaned log share) (jules's
jcl definition, computed on the seed-averaged share). Writes box/work/j6x/box4_j6x_<arm>_{va,ev,d6}.npy and prints seed counts."""
import glob
import numpy as np
std = lambda v: ((v - v.mean()) / v.std()).astype(np.float32)
for arm in ("b14", "r25", "avg"):
    for side in ("va", "ev", "d6"):
        fs = sorted(glob.glob(f"box/work/j6x/jclraw_{arm}_rocchio_b12_bua0.45*_{side}.npy")); assert len(fs) == 16, (arm, side, len(fs))
        sh = np.mean([np.load(f).astype(np.float64) for f in fs], 0).reshape(-1, 10)
        ls = np.log(sh + 1e-12); col = std((ls - ls.mean(1, keepdims=True)).ravel())
        np.save(f"box/work/j6x/box4_j6x_{arm}_{side}.npy", col); print(arm, side, len(fs), "seeds", col.shape)
