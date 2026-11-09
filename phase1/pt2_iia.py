#!/usr/bin/env python3
"""C1 outside-option (IIA) test (issue #23 pt2). Under MNL, P(i clicked) / P(no click) depends only on i's own
utility, not on the other candidates. Bin rows by own structural score, split by the competitors' log-sum-exp, and
compare the odds. Flat = MNL; falling with competitor strength = nested no-click; rising = consideration-type.

  python pt2_iia.py [gate tag, default base]   # uses data/warm_gate_<tag>.npz (sph_roc)
"""
import sys
import numpy as np
from scipy.optimize import minimize_scalar

args = [a for a in sys.argv[1:] if not a.startswith('--')]
z = np.load(f"data/warm_gate_{args[0] if args else 'base'}.npz")
s = z["sph_roc"].reshape(-1, 10).astype(np.float64); Y = z["y"].reshape(-1, 10)
if "--norm" in sys.argv:  # remove the per-user scale of the Rocchio score: divide each event by its spread
    s = (s - s.mean(1, keepdims=True)) / (s.std(1, keepdims=True) + 1e-9)
has = Y.max(1) > 0
# conditional-logit scale on clicked events
nll = lambda b: -(b * s[has][Y[has] == 1] - np.log(np.exp(b * s[has]).sum(1))).mean()
beta = minimize_scalar(nll, bounds=(0.1, 20), method="bounded").x
u = beta * s
print(f"fitted beta on sph_roc: {beta:.3f}")
lse_all = np.log(np.exp(u).sum(1, keepdims=True))
comp = np.log(np.maximum(np.exp(lse_all) - np.exp(u), 1e-300))  # log-sum-exp of the other 9
own = u.ravel(); cmp_ = comp.ravel(); y = Y.ravel(); none = np.repeat(~has, 10)
oq = np.quantile(own, np.linspace(0, 1, 6)); 
print("odds = clicks of row / rows in no-click events; columns = competitor log-sum terciles (within own-score bin)")
for a, b in zip(oq[:-1], oq[1:]):
    m = (own >= a) & (own <= b)
    cq = np.quantile(cmp_[m], [0, 1 / 3, 2 / 3, 1])
    cells = []
    for lo, hi in zip(cq[:-1], cq[1:]):
        mm = m & (cmp_ >= lo) & (cmp_ <= hi)
        k, n0 = y[mm].sum(), none[mm].sum()
        cells.append(f"{k / n0:.4f} ±{(k / n0) * np.sqrt(1 / max(k, 1) + 1 / max(n0, 1)):.4f}")
    print(f"  own u in [{a:+.2f},{b:+.2f}]: " + "   ".join(cells))
# summary slope: logistic of (click vs none) on own and competitor log-sum, among rows that are the click or in a no-click event
sel = (y == 1) | none
X = np.c_[own[sel], cmp_[sel], np.ones(sel.sum())]; t = y[sel].astype(float)
w = np.zeros(3)
for _ in range(25):  # Newton
    p = 1 / (1 + np.exp(-X @ w)); g = X.T @ (t - p); H = (X * (p * (1 - p))[:, None]).T @ X
    w += np.linalg.solve(H, g)
se = np.sqrt(np.diag(np.linalg.inv(H)))
print(f"logit(click vs none) = {w[0]:.3f}*own {w[1]:+.3f}*competitor_lse {w[2]:+.3f}   (se {se[0]:.3f}, {se[1]:.3f})")
print("MNL predicts own coefficient 1 and competitor coefficient 0.")
