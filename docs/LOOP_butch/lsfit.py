"""Caruana half-fits on a column subset. EXCL=comma names. python lsfit.py OUT mode seed...
mode full: half_mask(seed) over all val; mode h0/h1: half_mask(seed) within house half 0/1 (rng 42). Saves full-length count vectors."""
import sys, os; sys.path.insert(0, "/root/w/s")
import numpy as np
from blendrep import X, y, caruana, half_mask, n, names
ex = [e for e in os.environ.get("EXCL", "").split(",") if e]; assert all(e in names for e in ex), ex
keep = np.array([nm not in ex for nm in names])
H = np.repeat(np.random.default_rng(42).random(n // 10) < 0.5, 10)
out, mode = sys.argv[1], sys.argv[2]; os.makedirs(out, exist_ok=True)
for s in map(int, sys.argv[3:]):
    f = f"{out}/{mode}_{s}.npy"
    if os.path.exists(f): continue
    m = half_mask(s) if mode == "full" else half_mask(s, H if mode == "h0" else ~H)
    c = np.zeros(len(names)); c[keep] = caruana(X[m][:, keep], y[m]); np.save(f, c); print("done", mode, s, flush=True)
