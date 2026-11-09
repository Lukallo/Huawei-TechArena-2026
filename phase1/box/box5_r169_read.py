#!/usr/bin/env python3
"""R169 reads (vincent 09:42 pre-registration): per arm (A, A0, B, B0), per seed and 4-seed rank-mean bag, val AUC by val day 0 / 1 / 2
(global and within-slate = mean per-event AUC over events with a click), and the paired contrasts B-A (PRIMARY), B0-A, B-B0, A-A0 on days 1+2 pooled
(1000-event bootstrap over the days-1+2 events, P = share > 0) and on day 0. Decision (pre-registered): horizon REAL iff B-A days1+2 > 0 with
P >= 0.85 AND B-A day0 >= -0.0005.   python box/box5_r169_read.py
"""
import glob
import numpy as np
from scipy.stats import rankdata
from sklearn.metrics import roc_auc_score as AUC

C4 = 1737676800; Pz = np.load("adx/pool_rg/pool_r6_rg.npz"); T = np.load("data/train.npz")
y = Pz["y_va"].astype(int); va = Pz["va_rowidx"]; N = len(y); E = N // 10
day = np.floor((T["e_ts"][T["r_ev"][va]] - C4) / 86400).astype(int); dev = day[::10]; assert (day.reshape(-1, 10) == dev[:, None]).all()
print("val events by day:", {d: int((dev == d).sum()) for d in np.unique(dev)})
rows = lambda evs: (evs[:, None] * 10 + np.arange(10)).ravel()
def gauc(s, evs):
    Y, S = y.reshape(-1, 10)[evs], s.reshape(-1, 10)[evs]; k = (Y.sum(1) > 0) & (Y.sum(1) < 10)
    return float(np.mean([AUC(a, b) for a, b in zip(Y[k], S[k])]))
D = {"d0": np.flatnonzero(dev == 0), "d1": np.flatnonzero(dev == 1), "d2": np.flatnonzero(dev == 2)}; D["d12"] = np.r_[D["d1"], D["d2"]]
arms = {}
for a in ("A", "A0", "B", "B0"):
    fs = sorted(glob.glob(f"box/work/box5_r169/r169_{a}_s[0-9]_va.npy"))
    if not fs:
        continue
    ps = [np.load(f).astype(np.float64) for f in fs]
    for f, p in zip(fs, ps):
        print(f"  {f.split('/')[-1]:22s} all {AUC(y, p):.5f} | " + " ".join(f"{k} {AUC(y[rows(v)], p[rows(v)]):.5f}" for k, v in D.items()))
    bag = sum(rankdata(p) for p in ps) / (len(ps) * N); arms[a] = bag
    print(f"BAG {a:2s} ({len(ps)} seeds): all {AUC(y, bag):.5f} | global " + " ".join(f"{k} {AUC(y[rows(v)], bag[rows(v)]):.5f}" for k, v in D.items())
          + " | within " + " ".join(f"{k} {gauc(bag, v):.5f}" for k, v in D.items()))
rb = np.random.default_rng(1); ev12 = D["d12"]; BS = [ev12[rb.integers(0, len(ev12), len(ev12))] for _ in range(1000)]
for x, z in (("B", "A"), ("B0", "A"), ("B", "B0"), ("A", "A0")):
    if x not in arms or z not in arms:
        continue
    s1, s0 = arms[x], arms[z]; d = lambda r: AUC(y[r], s1[r]) - AUC(y[r], s0[r])
    bs = np.array([d(rows(e)) for e in BS]); d0 = d(rows(D["d0"])); d12 = d(rows(ev12))
    ok = (x, z) == ("B", "A") and d12 > 0 and (bs > 0).mean() >= 0.85 and d0 >= -0.0005
    print(f"{x}-{z}: days1+2 {d12:+.6f} (boot P {(bs > 0).mean():.3f}, p10 {np.percentile(bs, 10):+.6f}) | day0 {d0:+.6f} | d1 {d(rows(D['d1'])):+.6f} d2 {d(rows(D['d2'])):+.6f}"
          + (f"  -> horizon {'REAL' if ok else 'NOT shown'} (pre-registered rule)" if (x, z) == ("B", "A") else ""))
