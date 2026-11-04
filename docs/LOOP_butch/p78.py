import sys; sys.path.insert(0, "/root/w/s")
import numpy as np
from wauc import Sc, subsets, E
from multiprocessing import Pool
L = lambda f: np.load(f).astype(np.float64).ravel()
F = {"P5": "/root/w/dl/box2_PROBE_P5_va.npy", "P7": "/root/w/cand/box2_PROBE_P7_va.npy", "P8": "/root/w/cand/box2_PROBE_P8_va.npy"}
NEV = 52939
def run(a):
    A, B, frac = a; sa, sb = Sc(L(F[A])), Sc(L(F[B])); one = np.ones(E); d0 = sa.auc(one) - sb.auc(one)
    d = np.array([sa.auc(w) - sb.auc(w) for w in subsets(2000, frac, 31)])
    k = int(E * frac); scale = np.sqrt(k / (NEV * frac))                  # val subset size -> eval split size
    dev = (d - d0) * scale
    return (f"{A}-{B} split {int(frac*100)}%: full-val in-sample {d0:+.6f} | subset mean {d.mean():+.6f} P(>0) {(d > 0).mean():.3f} | noise sd at eval size {dev.std():.6f}"
            f" | 90% band {d0 + np.percentile(dev, 5):+.6f} .. {d0 + np.percentile(dev, 95):+.6f}")
J = [(a, "P5", f) for a in ("P7", "P8") for f in (0.7, 0.3, 0.5)] + [("P8", "P7", f) for f in (0.7, 0.3)]
with Pool(4) as p:
    for r in p.imap(run, J): print(r, flush=True)
