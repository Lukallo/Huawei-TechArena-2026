"""Fresh-eyes diag 4 (Fable): separable blend. Split every pool family's prediction into an event mass
m_f(e) = log sum_j p_fj and a log-share s_fj = log p_fj - m_f(e), and blend the two parts with separate weights.
Rank-stored GBDT bags are first mapped to probabilities by an isotonic fit (cross-fitted, 2 folds by user).
Compares on VAL_DAY=4 (pool rows): rank blend (board recipe) vs log-linear LR stack vs separable LR stack.
"""
import json
import time

import numpy as np
from scipy.stats import norm, rankdata
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score as AUC

t0 = time.time()
T = dict(np.load("data/train.npz"))
P = dict(np.load("data/pool/pool_r6_rg.npz"))
W = json.load(open("data/pool/pool_r6_rg.json"))["weights"]
R = P["va_rowidx"]; y = P["y_va"].astype(np.int8); n = len(R)
ev = T["r_ev"][R]; u = T["e_user"][ev].astype(np.int64)
del T
fold = (u * 2654435761 % 1000003) % 2
quart = (u * 40503 % 1000033) % 4
s = np.zeros(n)
for k, w in W.items():
    s += w * rankdata(P["va_" + k]) / n
rb = rankdata(s) / n
print(f"rank blend {AUC(y, rb):.5f}", flush=True)
ue, inv = np.unique(ev, return_inverse=True)
ycl = np.bincount(inv, weights=y) > 0


def evsum(x):
    return np.bincount(inv, weights=x)


def within(y, z):
    # pooled within-event AUC: rank inside event, compare clicked row to others (events with a click)
    o = np.lexsort((z, inv)); r = np.empty(n);
    # per-event rank via cumulative counting
    st = np.r_[0, np.flatnonzero(np.diff(inv[o]) != 0) + 1]
    cnt = np.diff(np.r_[st, n])
    pos = np.arange(n) - np.repeat(st, cnt)
    r[o] = pos / np.maximum(np.repeat(cnt, cnt) - 1, 1)
    return r[y == 1].mean()


fams = list(W)
L, M, S = [], [], []
for k in fams:
    x = P["va_" + k].astype(np.float64)
    if x.mean() > 0.4:  # rank-stored bag -> isotonic probability, cross-fitted
        p = np.zeros(n)
        for f in (0, 1):
            ir = IsotonicRegression(out_of_bounds="clip", y_min=1e-5, y_max=0.999).fit(x[fold != f], y[fold != f])
            p[fold == f] = ir.predict(x[fold == f])
        # break isotonic ties with the raw rank (tiny)
        p = np.clip(p, 1e-5, 0.999) * (1 + 1e-6 * x)
    else:
        p = np.clip(x, 1e-6, 0.999)
    lp = np.log(p)
    m = np.log(evsum(p))[inv]
    L.append(np.log(p / (1 - p))); M.append(m); S.append(lp - m)
    print(f"  {k:24s} global {AUC(y, p):.5f} within {within(y, lp):.5f} hasclick {AUC(ycl, np.log(evsum(p))):.5f}", flush=True)


def stack(cols, tag):
    X = np.column_stack(cols); X = (X - X.mean(0)) / X.std(0)
    z = np.zeros(n)
    for f in (0, 1):
        lr = LogisticRegression(C=1.0, max_iter=500).fit(X[fold != f], y[fold != f])
        z[fold == f] = X[fold == f] @ lr.coef_[0]
    a = AUC(y, z); dq = [AUC(y[quart == q], z[quart == q]) - AUC(y[quart == q], rb[quart == q]) for q in range(4)]
    print(f"{tag:28s} {a:.5f} ({a - AUC(y, rb):+.5f} vs rank blend; quarters {[round(v, 5) for v in dq]}) "
          f"within {within(y, z):.5f} hasclick {AUC(ycl, np.log(evsum(np.exp(z)))):.5f}", flush=True)
    return z


print(f"rank blend within {within(y, rb):.5f}")
stack(L, "log-linear LR (logit p_f)")
stack(M + S, "separable LR (m_f, s_f)")
# separable with the rank blend as anchor (does an m/s re-weighting add to the board recipe?)
zb = norm.ppf(rb * n / (n + 1))
stack([zb] + M + S, "rank-blend + (m_f, s_f)")
print(f"done [{time.time()-t0:.0f}s]")
