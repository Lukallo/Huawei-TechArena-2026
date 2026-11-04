import sys; sys.path.insert(0, "/root/w/s")
import numpy as np
from scipy.stats import rankdata
from scipy.special import ndtri
from scipy.optimize import minimize
from wauc import Sc, E
L = lambda f: np.load(f).astype(np.float64).ravel(); u = lambda v: rankdata(v) / len(v)
s = ndtri(rankdata(0.6 * u(L("/root/w/dl/box2_PROBE_P5_va.npy")) + 0.4 * u(L("/root/w/cand/box2_PROBE_P9_va.npy"))) / (E * 10 + 1))
T = np.load("/root/w/dl/data_npz/data/train.npz"); Z = np.load("/root/w/yva.npz"); y = Z["y"].astype(float)
ev = Z["ev"].reshape(-1, 10)[:, 0]; hb = np.digitize(np.diff(T["h_off"])[ev], [1, 3, 6, 15])
dw = L("/root/w/dl/vincent_delayw_va.npy")[::10]; aw = L("/root/w/butch_actw4d_fine_va.npy")[::10]
def fauc(sc, rows, w=None):   # exact weighted AUC on a row subset
    o = np.argsort(sc[rows], kind="mergesort"); ss = sc[rows][o]; yy = y[rows][o]; ww = np.ones(len(o)) if w is None else w[rows][o]
    st = np.r_[True, ss[1:] != ss[:-1]]; g = np.cumsum(st) - 1
    p = np.bincount(g, ww * yy); n = np.bincount(g, ww * (1 - yy)); cn = np.cumsum(n) - n
    return ((cn + 0.5 * n) * p).sum() / (p.sum() * n.sum())
rng = np.random.default_rng(0); halves = []
for rep in range(2): h = rng.random(E) < 0.5; halves += [h, ~h]
def tr(par, br):  # a_k, b_k for buckets 0..3, bucket 4 (15+) fixed at a=1,b=0
    a = np.r_[par[:4], 1.0]; b = np.r_[par[4:], 0.0]; return a[br] * s + b[br]
def run(bins, tag):
    br = np.repeat(bins, 10); out = {k: [] for k in ("std", "delay", "act")}; pars = []
    for k in range(4):
        trn = np.repeat(halves[k], 10); te = ~trn
        res = minimize(lambda p: -fauc(tr(p, br), trn), np.r_[np.ones(4), np.zeros(4)], method="Nelder-Mead", options={"maxiter": 400, "xatol": 1e-3, "fatol": 1e-8})
        s2 = tr(res.x, br); pars.append(np.round(res.x, 3).tolist())
        for leg, w in (("std", None), ("delay", np.repeat(dw, 10)), ("act", np.repeat(aw, 10))): out[leg].append(fauc(s2, te, w) - fauc(s, te, w))
    print(f"{tag}: " + " | ".join(f"{leg} sel [{v[0]*1e6:+.1f} {v[1]*1e6:+.1f}] conf [{v[2]*1e6:+.1f} {v[3]*1e6:+.1f}]" for leg, v in out.items()) + " e-6", flush=True)
    print("   fitted (a0..a3, b0..b3) per half:", pars, flush=True)
run(hb, "8a AFFINE per bucket, exact pooled AUC (NM)")
run(np.random.default_rng(400).permutation(hb), "8a placebo (buckets shuffled)")
