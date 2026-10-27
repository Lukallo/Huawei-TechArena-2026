#!/usr/bin/env python3
"""Item appeal test (docs/PROBE_TRANSFORMER.md section 9).

Twin-vs-real found that item popularity predicts the clicked candidate in real data but not in the twin. Here: does an
item term add to the structural model's score inside a within-event choice model, and does it add beyond LightGBM?

Per candidate: utility = a * logit(base) + w * z_item, fitted as a conditional logit over the 10 candidates of each
clicked VAL_DAY=4 event, 2-fold cross-fitted by event (fit on one half, score the other). base = the structural
probability (postU_pclick) or the LightGBM prediction. z = an item-level feature built before the cutoff.
Reported: within-event AUC with and without z, paired bootstrap over events, real data vs a twin.

  python appeal_test.py data/twin_b6
"""
import sys

import numpy as np
from scipy.optimize import minimize

rng = np.random.default_rng(0)
ZS = ["ft_b", "i_lc_all", "i_nusers", "i_imp", "i_ctr", "mf_bi"]


def load(d):
    cols = open(f"{d}/ovn_cols.txt").read().split()
    X = np.load(f"{d}/ovn_Xva.npy", mmap_mode="r"); y = np.load(f"{d}/ovn_yva.npy").reshape(-1, 10)
    has = y.max(1) == 1
    col = lambda c: np.asarray(X[:, cols.index(c)], dtype=np.float64).reshape(-1, 10)[has]
    lg = lambda p: np.log(np.clip(p, 1e-7, 1 - 1e-7) / (1 - np.clip(p, 1e-7, 1 - 1e-7)))
    out = dict(Y=y[has], struct=lg(col("postU_pclick")),
               lgb=lg(np.load(f"{d}/ovn_pva_lgb.npy").reshape(-1, 10)[has]))
    for z in ZS:
        v = col(z)
        if z.startswith("i_") and z != "i_ctr":
            v = np.log1p(np.maximum(v, 0))
        out[z] = (v - v.mean()) / (v.std() + 1e-9)
    return out


def fit(F, Y):
    def nll(t):
        u = F @ t; u -= u.max(1, keepdims=True); p = np.exp(u); p /= p.sum(1, keepdims=True)
        return -(np.log((p * Y).sum(1) + 1e-30)).sum(), -np.einsum("nk,nkf->f", Y - p, F)
    return minimize(nll, np.r_[1.0, np.zeros(F.shape[2] - 1)], jac=True, method="L-BFGS-B").x


def ranks(S, Y):
    sc = (S * Y).sum(1)[:, None]
    return ((sc > S) + 0.5 * (sc == S)).sum(1) / 9 - 1 / 18                 # per-event within AUC (clicked events)


def cross_fit(base, z, Y):
    n = len(Y); fold = rng.random(n) < 0.5; S0 = np.zeros_like(base); S1 = np.zeros_like(base); w = []
    for f in (True, False):
        tr, te = fold == f, fold != f
        F1 = np.stack([base, z], 2)
        t = fit(F1[tr], Y[tr]); w.append(t[1] / t[0])
        S1[te] = F1[te] @ t; S0[te] = base[te]
    return ranks(S0, Y), ranks(S1, Y), np.mean(w)


def boot(d):
    m = [rng.integers(0, len(d), len(d)) for _ in range(300)]
    b = [d[i].mean() for i in m]
    return d.mean(), np.percentile(b, 2.5), np.percentile(b, 97.5)


for name, d in (("real", "data"), ("twin", sys.argv[1])):
    D = load(d)
    print(f"\n{name} ({d}): {len(D['Y']):,} clicked val events")
    for base in ("struct", "lgb"):
        print(f"  base = {base}: within-event AUC {ranks(D[base], D['Y']).mean():.4f}")
        for z in ZS:
            r0, r1, w = cross_fit(D[base], D[z], D["Y"])
            g, lo, hi = boot(r1 - r0)
            print(f"    + {z:9s} weight/base {w:+.3f}   gain {g:+.5f} [{lo:+.5f}, {hi:+.5f}]")
