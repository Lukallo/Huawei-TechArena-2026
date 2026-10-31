#!/usr/bin/env python3
"""Q18 light gate: share-only recombination, P(any) from the control model, shares from the exposure bag.
The exposure bag (pt2tsx24g_pva_bag) is a rank bag, so it is first mapped to probabilities by isotonic regression,
2-fold by user (monotone, so its own ranking is kept). Control = the no-exposure tsf20 GBDT (pt2tsf20_pva_lgb) and
the no-exposure K24 GBDT (pt2tsx24_pva_lgb), both probabilities. Recombined p_i = P_ctrl(any)^a P_expo(any)^(1-a)
* s_i^expo, a on a grid, chosen on the other user fold. Same-event quantities only (no leak).
"""
import numpy as np
from sklearn.isotonic import IsotonicRegression
from sklearn.metrics import roc_auc_score as AUC

from r5l_q26_resid import within_auc

T = np.load("data/train.npz")
R = np.load("data/pt2tsf20_Rva.npy"); y = np.load("data/pt2tsf20_yva.npy").astype(np.float64)
assert (np.load("data/pt2tsx24g_Rva.npy") == R).all() and (np.load("data/pt2tsx24_Rva.npy") == R).all()
u = T["r_user"][R].astype(np.int64); fold = (u * 2654435761 % 1000003) % 2
bag = np.load("data/pt2tsx24g_pva_bag.npy").astype(np.float64)
print(f"bag mean {bag.mean():.4f} (CTR {y.mean():.4f}); bag global {AUC(y, bag):.5f}")
pe = np.zeros(len(y))
for f in (0, 1):
    ir = IsotonicRegression(out_of_bounds="clip", y_min=1e-5, y_max=1 - 1e-5).fit(bag[fold != f], y[fold != f])
    pe[fold == f] = ir.predict(bag[fold == f])
# isotonic ties would cost AUC: break them with the bag rank
pe = pe + 1e-9 * (bag - bag.mean())
print(f"calibrated expo: global {AUC(y, pe):.5f}, mean {pe.mean():.4f}")
Y = y.reshape(-1, 10); hc = Y.max(1); ef = fold.reshape(-1, 10)[:, 0]
sany = lambda p: 1 - np.prod(1 - p.reshape(-1, 10), 1)
Pe = sany(pe); Se = pe.reshape(-1, 10) / pe.reshape(-1, 10).sum(1, keepdims=True)
print(f"event has-click AUC: expo {AUC(hc, Pe):.5f}")
uu, inv = np.unique(u, return_inverse=True); rng = np.random.default_rng(0)
wts = [np.bincount(rng.integers(0, len(uu), len(uu)), minlength=len(uu))[inv] for _ in range(150)]
ref = np.array([AUC(y, pe, sample_weight=w) for w in wts])
for name in ("pt2tsf20_pva_lgb", "pt2tsx24_pva_lgb"):
    pc = np.load(f"data/{name}.npy").astype(np.float64); Pc = sany(pc)
    print(f"\n[{name}] global {AUC(y, pc):.5f}; has-click AUC {AUC(hc, Pc):.5f}; "
          f"corr(Pe-Pc, Pe) {np.corrcoef(Pe - Pc, Pe)[0, 1]:+.3f}")
    grid = np.linspace(0, 1, 11); out = np.zeros(len(y)); chosen = []
    for f in (0, 1):
        tr = np.repeat(ef != f, 10)
        best = None
        for a in grid:
            P = np.exp(a * np.log(Pc) + (1 - a) * np.log(Pe))
            p = (P[:, None] * Se).ravel()
            g = AUC(y[tr], p[tr])
            if best is None or g > best[0]:
                best = (g, a)
        a = best[1]; chosen.append(a)
        P = np.exp(a * np.log(Pc) + (1 - a) * np.log(Pe)); out[~tr] = (P[:, None] * Se).ravel()[~tr]
    for a in (0.0, 0.5, 1.0):
        P = np.exp(a * np.log(Pc) + (1 - a) * np.log(Pe)); p = (P[:, None] * Se).ravel()
        print(f"   a={a:.1f} global {AUC(y, p):.5f} ({AUC(y, p) - AUC(y, pe):+.5f})")
    d = np.array([AUC(y, out, sample_weight=w) for w in wts]) - ref
    quart = (u * 40503 % 1000033) % 4
    dq = [AUC(y[quart == q], out[quart == q]) - AUC(y[quart == q], pe[quart == q]) for q in range(4)]
    print(f"   cross-fit a {chosen}: global {AUC(y, out):.5f}  vs expo {AUC(y, out) - AUC(y, pe):+.5f}  boot "
          f"[{np.percentile(d, 2.5):+.5f}, {np.percentile(d, 97.5):+.5f}]  quarters {[f'{x:+.5f}' for x in dq]}  "
          f"within {within_auc(y, out) - within_auc(y, pe):+.5f}")
