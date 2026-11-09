#!/usr/bin/env python3
"""Paradigm-shift battery 2 (issue #23): what bends the link f(cos) inside the softmax?

Battery 1 (ps_scale_tests.py, L1) found the real link flattens for strongly disliked candidates
(cos -1 -> -3.9 against -5.3 for a straight line) while the one-beta null is straight. Two readings:
  (a) item-vector error: a rare item's estimated cos is partly random, which acts like a floor at low cos;
  (b) the generator has a floor, e.g. a share of clicks that ignore taste.
(a) predicts the bend lives in rare items and vanishes on slates of well-estimated items; (b) predicts it stays.

  PS_MODE=real|null VAL_DAY=4 K_SVD=14 python ps_link_tests.py
"""
import numpy as np
from scipy.optimize import minimize

from ps_common import CE, IT, MODE, REP, S, TT, YL, F32, fe, nA, nB, EU, s0, g0, softmax, log  # noqa: F401

kn = np.linspace(-1, 1, 9)
icl = S.icl                                        # pre-cutoff clicks per item (taste_exp click log before c)


def hat(t):
    t = np.clip(t, -1, 1); B = np.zeros(t.shape + (len(kn),), F32); w = kn[1] - kn[0]
    for k in range(len(kn)):
        B[..., k] = np.maximum(0, 1 - np.abs(t - kn[k]) / w)
    return B


def fit_link(m, group=None, ng=1):
    """Within-slate logit u = f_g(t) + g*rep on events m; f_g piecewise linear on kn, one curve per candidate group."""
    t, r, y = TT[m], REP[m], YL[m]
    gid = np.zeros(t.shape, np.int64) if group is None else group[m]
    B = hat(t); nk = len(kn)
    G = np.zeros(t.shape + (ng * nk,), F32)
    for gg in range(ng):
        G[..., gg * nk:(gg + 1) * nk] = B * (gid == gg)[..., None]

    def f(th):
        p = softmax(G @ th[:-1] + th[-1] * r)
        return -(np.log(p + 1e-30) * y).sum(), -np.append(np.einsum("nk,nkb->b", y - p, G), ((y - p) * r).sum())
    th = minimize(f, np.append(np.tile(s0 * kn, ng), g0), jac=True, method="L-BFGS-B").x
    W = th[:-1].reshape(ng, nk)
    return W - W[:, [4]], th[-1]


def show(tag, W, n):
    for k, w in enumerate(W):
        lo, hi = w[0], w[-1]
        print(f"{tag} [{MODE}] {k}: n={n[k]:>9,}  curve {np.round(w, 2).tolist()}  "
              f"neg/pos end ratio {-lo / hi:.2f}", flush=True)


# L1 again for reference (all clicked events)
W, g = fit_link(CE)
show("L1 all", W, [CE.sum()])

# L2: one curve per candidate item-popularity tercile (rare / mid / common by pre-cutoff clicks)
cnt = icl[IT]
q = np.digitize(cnt, np.percentile(cnt[CE], [33.3, 66.7]))
W, g = fit_link(CE, q, 3)
show("L2 item-pop tercile", W, [int((q[CE] == k).sum()) for k in range(3)])
print(f"   tercile edges (clicks): {np.percentile(cnt[CE], [33.3, 66.7]).tolist()}", flush=True)

# L3: one curve per user taste-information tercile (other-fold clicks the taste was built from)
ninfo = np.where(fe == 0, nB[EU], nA[EU])
qu = np.digitize(ninfo, np.percentile(ninfo[CE], [33.3, 66.7]))
W, g = fit_link(CE, np.repeat(qu[:, None], 10, 1), 3)
show("L3 user-info tercile", W, [int((qu[CE] == k).sum()) for k in range(3)])

# L5: only slates whose 10 candidates are all well estimated (selection on the slate, label-free)
for th in (10, 20, 40):
    m = CE & (cnt.min(1) >= th)
    if m.sum() < 2000:
        print(f"L5 [{MODE}] all candidates >= {th} clicks: only {m.sum()} events, skipped", flush=True); continue
    W, g = fit_link(m)
    show(f"L5 slate-min>={th}", W, [m.sum()])

# L4: uniform-floor mixture P = (1 - eps) * softmax(s t + g rep) + eps / 10
t, r, y = TT[CE], REP[CE], YL[CE]


def fm(th):
    s, gg, a = th; eps = 1 / (1 + np.exp(-a))
    sm = softmax(s * t + gg * r); p = (1 - eps) * sm + eps / 10
    pc = (p * y).sum(1); smc = (sm * y).sum(1)
    w = (1 - eps) * smc / pc                              # share of the clicked prob from the softmax part
    ds = (w * ((y * t).sum(1) - (sm * t).sum(1))).sum(); dg = (w * ((y * r).sum(1) - (sm * r).sum(1))).sum()
    da = (((-smc + 0.1) / pc) * eps * (1 - eps)).sum()
    return -np.log(pc).sum(), -np.array([ds, dg, da])


th = minimize(fm, [s0, g0, -3.0], jac=True, method="L-BFGS-B").x
print(f"L4 [{MODE}] floor mixture: eps={1 / (1 + np.exp(-th[2])):.4f}  s={th[0]:.3f}  g={th[1]:.3f}", flush=True)
