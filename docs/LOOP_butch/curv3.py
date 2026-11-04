import sys; sys.path.insert(0, "/root/w/s")
import numpy as np
from scipy.stats import rankdata
from wauc import Sc, E
L = lambda f: np.load(f).astype(np.float64).ravel()
p5, p9 = L("/root/w/dl/box2_PROBE_P5_va.npy"), L("/root/w/cand/box2_PROBE_P9_va.npy")
u5, u9 = rankdata(p5) / len(p5), rankdata(p9) / len(p9); D = u9 - u5; one = np.ones(E); a0 = Sc(u5).auc(one)
f = lambda Dx, s: Sc(u5 + s * Dx).auc(one) - a0
for seed in (0, 1, 2):
    Dp = D.reshape(-1, 10)[np.random.default_rng(seed).permutation(E)].ravel()
    res = []
    for lam in (0.55, 0.6, 0.65, 0.7, 0.75, 0.8):
        Dl = lam * D + np.sqrt(1 - lam ** 2) * Dp          # keep total magnitude ~ the same
        res.append((lam, f(Dl, 1.0) * 1e6, f(Dl, 0.4) * 1e6))
    r = np.array(res); lam_star = np.interp(-39, r[:, 1], r[:, 0]); f04 = np.interp(-39, r[:, 1], r[:, 2])
    print(f"seed {seed}: " + " | ".join(f"lam {a:.2f}: f(1) {b:+.0f} f(.4) {c:+.0f}" for a, b, c in res) + f"  => at f(1) = -39: lam {lam_star:.2f}, f(0.4) {f04:+.1f}")
