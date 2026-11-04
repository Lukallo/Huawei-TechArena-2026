import sys; sys.path.insert(0, "/root/w/s")
import numpy as np
from wauc import Sc, E
from multiprocessing import Pool
L = lambda f: np.load(f).astype(np.float64).ravel()
F = {"P5": "/root/w/dl/box2_PROBE_P5_va.npy", "P7": "/root/w/cand/box2_PROBE_P7_va.npy", "P8": "/root/w/cand/box2_PROBE_P8_va.npy", "P9": "/root/w/cand/box2_PROBE_P9_va.npy"}
NEV = 52939
def run(ab):
    A, B = ab; sa, sb = Sc(L(F[A])), Sc(L(F[B])); one = np.ones(E); d0 = sa.auc(one) - sb.auc(one); g = np.random.default_rng(3)
    d = np.array([sa.auc(w) - sb.auc(w) for w in (np.bincount(g.integers(0, E, E), minlength=E).astype(float) for _ in range(1000))])
    s2 = d.var() * E                       # per-event variance of the delta
    out = [f"{A}-{B}: val in-sample {d0:+.6f}, val se {d.std():.6f}"]
    for f in (0.3, 0.5, 0.7):
        n = NEV * f
        sp = np.sqrt(s2 / n + s2 / E)       # predicted split delta given the val estimate (split sampling + val sampling, no shift)
        sw = np.sqrt(s2 * (1 - f) / n)      # split vs full-eval (for comparing the public and private halves of one file)
        out.append(f"  {int(f*100)}% split: predictive sd {sp:.6f} -> 90% band {d0 - 1.645*sp:+.6f}..{d0 + 1.645*sp:+.6f}, P(>0) {0.5*(1+__import__('math').erf(d0/sp/2**0.5)):.3f}; split-vs-full-eval sd {sw:.6f}")
    return "\n".join(out)
with Pool(3) as p:
    for r in p.imap(run, [("P9", "P5"), ("P9", "P7")]): print(r, flush=True)
