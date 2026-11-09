"""box4 P4 screen (laptop / Perplexity): per-history-item similarity columns vs the r6_rg pool, within-event.

Columns per candidate, sphere-8 space (box4 K24 sphfit at the day-4 cutoff, honest for the day-4 val events), from the event's
own history (all entries are pre-cutoff for these first events): max cos to any history item, mean of the top-3 cos, cos to the
last 1 / mean of last 3 / last 5 items, count of history items with cos > 0.5 / 0.7, and the mean-profile cos (Rocchio-like
reference). Screen: conditional logit (softmax over the 10 rows of clicked events) on the pool's rank-probit blend plus one
column; reports beta, LR vs pool alone and the within-AUC of pool + beta*column. A column worth a head build needs LR >> 10
and a visible within gain. Also the column's own within-AUC.
  python box/box4_p4hist.py [VEC=box/work/k24/sphfit_c1737676800_k24_lw.npy]
"""
import json, os
import numpy as np
from scipy.optimize import minimize
from scipy.stats import norm, rankdata

T = np.load("data/train.npz"); Z = np.load("adx/pool_rg/pool_r6_rg.npz")
W = json.load(open("adx/pool_rg/pool_r6_rg.json"))["weights"]
V = np.load(os.environ.get("VEC", "box/work/k24/sphfit_c1737676800_k24_lw.npy")); V = V / np.linalg.norm(V, axis=1, keepdims=True)
vri = Z["va_rowidx"]; pr = lambda v: norm.ppf((rankdata(v) - 0.5) / len(v))
p = sum(pr(Z["va_" + k]) * w for k, w in W.items()) / sum(W.values())
o = np.lexsort((vri, T["r_ev"][vri])); rows = vri[o]; p = p[o]
ev = T["r_ev"][rows]; E = len(rows) // 10
I = T["r_item"][rows].reshape(E, 10); Y = T["r_click"][rows].reshape(E, 10).astype(float); P = p.reshape(E, 10)
evid = ev.reshape(E, 10)[:, 0]; HO, HI = T["h_off"], T["h_item"]
names = ["maxcos", "top3", "last1", "last3", "last5", "n05", "n07", "meancos", "hlen"]
X = np.zeros((len(names), E, 10))
for e in range(E):
    h = HI[HO[evid[e]]:HO[evid[e] + 1]]
    if len(h) == 0: continue
    G = V[I[e]] @ V[h].T                                         # (10, H), history oldest -> newest
    srt = np.sort(G, 1)[:, ::-1]
    m = V[h].mean(0); m = m / (np.linalg.norm(m) + 1e-9)
    X[:, e] = [srt[:, 0], srt[:, :3].mean(1), G[:, -1], G[:, -3:].mean(1), G[:, -5:].mean(1),
               (G > 0.5).sum(1), (G > 0.7).sum(1), V[I[e]] @ m, np.full(10, len(h))]
c = Y.sum(1) > 0; Yc = Y[c]; Pz = P / P.std()

def wauc(S):
    r = np.apply_along_axis(rankdata, 1, S[c]); return float((((r * Yc).sum(1)) - 1).mean() / 9)

def fit(F):
    Fc = np.stack([f[c] for f in [Pz] + F], -1)
    def nll(b):
        u = Fc @ b; m = u.max(1, keepdims=True); return -(((u - m) - np.log(np.exp(u - m).sum(1, keepdims=True))) * Yc).sum()
    r = minimize(nll, np.r_[1.0, np.zeros(len(F))], method="BFGS"); return r.x, -r.fun

b0, ll0 = fit([]); print(f"pool within-AUC {wauc(P):.4f}  (events {c.sum():,})")
for j, n in enumerate(names[:-1]):
    f = X[j]; f = (f - f.mean()) / (f.std() + 1e-9)
    b, ll = fit([f])
    print(f"{n:8s} own within {wauc(X[j]):.4f} | beta {b[1]:+.4f} LR {2 * (ll - ll0):7.1f} | pool+col within {wauc(Pz * b[0] + f * b[1]):.4f}")
Fz = [(X[j] - X[j].mean()) / (X[j].std() + 1e-9) for j in range(len(names) - 1)]
b, ll = fit(Fz); print(f"all 8 together: LR {2 * (ll - ll0):.1f}, pool+cols within {wauc(sum([Pz * b[0]] + [f * bb for f, bb in zip(Fz, b[1:])])):.4f}")
