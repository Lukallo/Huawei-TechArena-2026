#!/usr/bin/env python3
"""vincent gate library: base = probit-rank(P5 val side); cand = base + g * col (col standardised, already within-slate demeaned);
house splits = box2/box1 rng(0): rep 0 -> splits {0,1} (SELECT), rep 1 -> splits {2,3} (CONFIRM); g picked on each split's train half.
confirm bootstrap: rep-1 stitched out-of-fold score vs base, 1000 event resamples (presorted weighted AUC)."""
import numpy as np
from scipy.special import ndtri
from scipy.stats import rankdata
from sklearn.metrics import roc_auc_score as AUC

Z = np.load("adx/pool_rg/pool_r6_rg.npz"); y = Z["y_va"].astype(int); N = len(y); E = N // 10
GRID = np.array([-0.06, -0.04, -0.03, -0.02, -0.015, -0.01, -0.005, 0, 0.005, 0.01, 0.015, 0.02, 0.03, 0.04, 0.06])
_rng = np.random.default_rng(0); SPL = []
for _ in range(2):
    h = np.repeat(_rng.random(E) < 0.5, 10); SPL += [h, ~h]

def pr(x):
    return ndtri(rankdata(x) / (len(x) + 1))

def base_of(path):
    return pr(np.load(path).ravel().astype(float))

def within(x, std=True):
    m = x.reshape(-1, 10).mean(1, keepdims=True); d = (x.reshape(-1, 10) - m).ravel()
    return d / (d.std() + 1e-12) if std else d

def gate(b, c, grid=GRID):
    """returns deltas[4], gs[4], stitched rep-0 and rep-1 out-of-fold scores"""
    ds, gs, outs = [], [], [np.zeros(N), np.zeros(N)]
    for k, tr in enumerate(SPL):
        te = ~tr
        a = [AUC(y[tr], b[tr] + g * c[tr]) for g in grid]; g = float(grid[int(np.argmax(a))])
        ds.append(AUC(y[te], b[te] + g * c[te]) - AUC(y[te], b[te])); gs.append(g); outs[k // 2][te] = (b + g * c)[te]
    return np.array(ds), gs, outs

_BW = None
def boot(s, b, B=1000, seed=1):
    global _BW
    if _BW is None:
        r = np.random.default_rng(seed); _BW = [np.repeat(np.bincount(r.integers(0, E, E), minlength=E).astype(float), 10) for _ in range(B)]
    def prep(sc):
        o = np.argsort(sc, kind="mergesort"); _, inv = np.unique(sc[o], return_inverse=True); return o, inv
    po, pb = prep(s), prep(b)
    def wauc(p, w):
        o, inv = p; wo = w[o]; yo = y[o]
        wp = np.bincount(inv, wo * yo); wn = np.bincount(inv, wo * (1 - yo)); cn = np.cumsum(wn) - wn
        return ((cn + 0.5 * wn) * wp).sum() / (wp.sum() * wn.sum())
    d = np.array([wauc(po, w) - wauc(pb, w) for w in _BW])
    return float((d > 0).mean()), float(np.percentile(d, 10))

def fmt(name, ds, gs):
    return (f"{name}: sel{{0,1}} {ds[:2].mean():+.6f} conf{{2,3}} {ds[2:].mean():+.6f} all {ds.mean():+.6f} "
            f"[{' '.join(f'{x*1e6:.0f}' for x in ds)}]e-6 ({int((ds > 0).sum())}/4) g {gs}")

def boot_ph(b, c, gs, B=1000, seed=1):
    """PER-HALF bootstrap (box5 09:14 form, declared vincent 09:2x before use): for each confirm split k in {2,3}, resample events of
    its TEST half, AUC(b + g_k c) - AUC(b) on the resample; average the two halves per draw. Returns P(>0), p10."""
    r = np.random.default_rng(seed); d = np.zeros(B)
    for k in (2, 3):
        te = np.where(~SPL[k])[0]; ev = np.unique(te // 10); s = b + gs[k] * c
        for i in range(B):
            e = r.choice(ev, len(ev)); idx = (e[:, None] * 10 + np.arange(10)).ravel()
            d[i] += 0.5 * (AUC(y[idx], s[idx]) - AUC(y[idx], b[idx]))
    return float((d > 0).mean()), float(np.percentile(d, 10))
