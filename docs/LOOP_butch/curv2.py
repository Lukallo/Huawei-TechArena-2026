import sys; sys.path.insert(0, "/root/w/s")
import numpy as np
from scipy.stats import rankdata
from wauc import Sc, E
L = lambda f: np.load(f).astype(np.float64).ravel()
p5, p9 = L("/root/w/dl/box2_PROBE_P5_va.npy"), L("/root/w/cand/box2_PROBE_P9_va.npy")
u5, u9 = rankdata(p5) / len(p5), rankdata(p9) / len(p9); D = u9 - u5
S = [0, 0.2, 0.4, 0.6, 0.8, 1.0]; one = np.ones(E)
def curve(Dx):
    f = np.array([Sc(u5 + s * Dx).auc(one) for s in S]); f -= f[0]
    X = np.c_[S, -np.array(S) ** 2]; al, be = np.linalg.lstsq(X, f, rcond=None)[0]; return f, al, be
f, al, be = curve(D); print(f"real D: alpha {al*1e6:+.1f} beta {be*1e6:+.1f}  f(1) {f[-1]*1e6:+.1f}")
g = np.random.default_rng(0)
for k in range(3):
    perm = g.permutation(E); Dp = D.reshape(-1, 10)[perm].ravel()          # D of a random other event: same magnitude & within structure, no info
    f, al, be = curve(Dp); print(f"event-permuted D (no info): alpha {al*1e6:+.1f} beta {be*1e6:+.1f}  f(0.4) {f[2]*1e6:+.1f} f(1) {f[-1]*1e6:+.1f}")
