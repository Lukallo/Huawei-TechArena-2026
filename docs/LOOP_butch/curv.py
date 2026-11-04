import sys; sys.path.insert(0, "/root/w/s")
import numpy as np
from math import erf, sqrt
from scipy.stats import rankdata
from wauc import Sc, E
L = lambda f: np.load(f).astype(np.float64).ravel()
p5, p9 = L("/root/w/dl/box2_PROBE_P5_va.npy"), L("/root/w/cand/box2_PROBE_P9_va.npy")
u5, u9 = rankdata(p5) / len(p5), rankdata(p9) / len(p9)
S = [0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.8, 1.0]
sc = [Sc((1 - s) * u5 + s * u9) for s in S]
def fit(w):
    f = np.array([x.auc(w) for x in sc]); f = f - f[0]
    X = np.c_[S, np.array(S) - np.array(S) ** 2]; a, c = np.linalg.lstsq(X, f, rcond=None)[0]
    return f, a, c
one = np.ones(E); f, a, c = fit(one)
print("val f(s) e-6:", dict(zip(S, np.round(f * 1e6, 1)))); print(f"val fit: a {a*1e6:+.1f}  c {c*1e6:+.1f} (e-6)")
# curvature on public-sized subsets (30 % of eval ~ 15.9k events; val subset of 14.4k)
g = np.random.default_rng(4); cs, as_ = [], []
for _ in range(300):
    w = np.zeros(E); w[g.choice(E, int(E * 0.3), replace=False)] = 1
    _, a_, c_ = fit(w); cs.append(c_); as_.append(a_)
cs, as_ = np.array(cs), np.array(as_)
# given a (the P9 delta) on the same split, curvature conditional sd
b = np.cov(cs, as_)[0, 1] / as_.var(); cres = cs - b * (as_ - as_.mean())
print(f"30 % subsets: c mean {cs.mean()*1e6:+.1f} sd {cs.std()*1e6:.1f}; corr(c, a) {np.corrcoef(cs, as_)[0,1]:+.2f}; c | a residual sd {cres.std()*1e6:.1f} (e-6)")
