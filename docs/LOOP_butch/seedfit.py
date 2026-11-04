"""half-fit worker: python seedfit.py OUTDIR seed [seed ...]  -> OUTDIR/cnt_<seed>.npy (Caruana-48 counts on half(seed), full val)"""
import sys; sys.path.insert(0, "/root/w/s")
import numpy as np, os
from blendrep import X, y, caruana, half_mask
out = sys.argv[1]; os.makedirs(out, exist_ok=True)
for s in map(int, sys.argv[2:]):
    f = f"{out}/cnt_{s}.npy"
    if os.path.exists(f): continue
    m = half_mask(s); np.save(f, caruana(X[m], y[m])); print("done", s, flush=True)
