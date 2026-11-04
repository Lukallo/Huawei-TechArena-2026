"""honest worker: python hfit.py OUT side seed... ; fits Caruana on half_mask(seed) & house-half(side) (house half = rng(42) events)"""
import sys; sys.path.insert(0, "/root/w/s")
import numpy as np, os
from blendrep import X, y, caruana, half_mask, n
H = np.repeat(np.random.default_rng(42).random(n // 10) < 0.5, 10)
out, side = sys.argv[1], int(sys.argv[2]); os.makedirs(out, exist_ok=True)
for s in map(int, sys.argv[3:]):
    f = f"{out}/h{side}_{s}.npy"
    if os.path.exists(f): continue
    m = half_mask(s, H if side == 0 else ~H); np.save(f, caruana(X[m], y[m])); print("done", side, s, flush=True)
