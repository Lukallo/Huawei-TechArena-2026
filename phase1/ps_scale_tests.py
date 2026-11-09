#!/usr/bin/env python3
"""Paradigm-shift battery 1 (issue #23): do users or items differ in choice SHARPNESS (vector length = logit scale)?

Every earlier geometry test scored candidates inside one event, where a per-user scale multiplies all ten
scores and cannot change the ranking, and user_geom.py normalised the user vectors before looking.
So "users are unit vectors" was never tested. These checks look at the scale directly.

  VAL_DAY=4 K_SVD=14 python ps_scale_tests.py real     # Huawei labels
  VAL_DAY=4 K_SVD=14 python ps_scale_tests.py null     # labels re-simulated with ONE beta (our current assumption)
  VAL_DAY=4 K_SVD=14 python ps_scale_tests.py hetero   # re-simulated with Gaussian-length users (power check)

Cross-fitting: every pre-cutoff click (warm-up and train) goes to fold A or B at random, so a user's taste from
fold B is independent of the choices scored in fold A. Only labels before the cutoff c are used, except in the
validation checks (U5, U6), which score the held-out VAL_DAY=4 events.
"""
import sys

import numpy as np
from sklearn.metrics import roc_auc_score

from ps_common import *  # noqa: F401,F403
from ps_common import MODE, S, rng  # noqa: F401

# ---------------------------------------------------------------- U1: is a user's sharpness stable across folds?
sA, _ = user_scale(CE & (fe == 0)); sB, _ = user_scale(CE & (fe == 1))
nAe = np.bincount(EU[CE & (fe == 0)], minlength=NU); nBe = np.bincount(EU[CE & (fe == 1)], minlength=NU)
TAU2 = {}
for mn in (3, 6, 10):
    ok = (nAe >= mn) & (nBe >= mn)
    X = np.log1p(np.column_stack([nAe[ok], nBe[ok], nA[ok], nB[ok]]))
    r, cv = corr_resid(sA[ok], sB[ok], X); TAU2[mn] = max(cv, 0.0)
    print(f"U1 [{MODE}] users with >= {mn:2d} clicked events per fold: {ok.sum():6,}  "
          f"partial corr(s_A, s_B) = {r:+.4f} (+-{2 / np.sqrt(ok.sum()):.4f})  implied scale SD {np.sqrt(max(cv, 0)):.3f}", flush=True)

# ---------------------------------------------------------------- U2: sharp users click more often? (norm, not c_u)
okU = (nAe >= 3) & (nBe >= 3)
nev = np.bincount(EU, minlength=NU); rate = np.bincount(EU, weights=YL.max(1), minlength=NU) / np.maximum(nev, 1)
r, _ = corr_resid((sA + sB)[okU] / 2, rate[okU], np.log1p(np.column_stack([nev[okU], nA[okU] + nB[okU]])))
print(f"U2 [{MODE}] partial corr(user scale, user has-click rate) = {r:+.4f} (+-{2 / np.sqrt(okU.sum()):.4f})  "
      "(norm hypothesis predicts > 0; null keeps the real has-click flag)", flush=True)

# ---------------------------------------------------------------- I1/I2: item multiplier and item bias across folds
for kind in ("scale", "bias"):
    aA, cA = item_param(CE & (fe == 0), kind); aB, cB = item_param(CE & (fe == 1), kind)
    for mn in (4, 8, 15):
        ok = (cA >= mn) & (cB >= mn)
        r, _ = corr_resid(aA[ok], aB[ok], np.log1p(np.column_stack([cA[ok], cB[ok]])))
        print(f"I-{kind} [{MODE}] items with >= {mn} clicks per fold: {ok.sum():6,}  partial corr = {r:+.4f} "
              f"(+-{2 / np.sqrt(max(ok.sum(), 1)):.4f})", flush=True)

# ---------------------------------------------------------------- L1: shape of the link f(cos) inside the softmax
kn = np.linspace(-1, 1, 9)


def hat(t):
    t = np.clip(t, -1, 1); B = np.zeros(t.shape + (len(kn),), F32); w = kn[1] - kn[0]
    for k in range(len(kn)):
        B[..., k] = np.maximum(0, 1 - np.abs(t - kn[k]) / w)
    return B


Bm, Rm, Ym = hat(TT[CE]), REP[CE], YL[CE]


def fl(th):
    z = Bm @ th[:-1] + th[-1] * Rm; p = softmax(z)
    return -(np.log(p + 1e-30) * Ym).sum(), -np.append(np.einsum("nk,nkb->b", Ym - p, Bm), ((Ym - p) * Rm).sum())


wl = minimize(fl, np.append(s0 * kn, g0), jac=True, method="L-BFGS-B").x
print(f"L1 [{MODE}] link value at cos knots {np.round(kn, 2).tolist()}:", np.round(wl[:-1] - wl[4], 2).tolist(),
      " linear would be", np.round(s0 * kn, 2).tolist(), flush=True)

if MODE != "real":
    sys.exit(0)

# ---------------------------------------------------------------- U5/U6: out-of-sample on the VAL_DAY=4 events
sP, hP = user_scale(CE)                                  # pooled per-user scale, both folds
okP = ncl >= 3
tau2 = TAU2[3]                                           # signal variance = cross-fold covariance (U1)
print(f"U5 pooled per-user scale: SD {np.std(sP[okP]):.3f}, signal SD from U1 {np.sqrt(tau2):.3f}", flush=True)
ru, rep, Z0, gam = S.ru, S.rep, S.Z0, S.gam
pb = S.pclick(Z0)
for lam in (0.5, 1.0, 2.0):                              # lam scales the empirical-Bayes prior strength
    if tau2 <= 0:
        break
    sh = s0 + (sP - s0) * hP / (hP - 0.5 + lam / tau2)  # undo the MAP prior 0.5, re-shrink to N(s0, tau2 / lam)
    ratio = np.where(ncl > 0, sh / s0, 1.0).astype(F32)
    Zn = ratio[ru] * (Z0 - gam * rep) + gam * rep
    print(f"U5 per-user scale, prior x{lam}:", S.fmt("", S.compare(pb, S.pclick(Zn))), flush=True)
    Ev = lambda Z: np.log(np.exp(Z.reshape(-1, 10)).sum(1))  # event log-sum-exp = has-click score at fixed c0
    print(f"   has-click event AUC: base {roc_auc_score(S.has, Ev(Z0)):.4f}  new {roc_auc_score(S.has, Ev(Zn)):.4f}", flush=True)

# U6: top-1 calibration on val, by pre-cutoff scale tercile (heterogeneity predicts the gap grows with scale)
Zc = Z0.reshape(-1, 10)[S.has]; pc = softmax(Zc); yc = S.Y[S.has]
hit = yc[np.arange(len(yc)), Zc.argmax(1)]; exp1 = pc.max(1)
uc = S.ue[S.has]; m = ncl[uc] >= 3
q = np.digitize(sP[uc], np.percentile(sP[uc][m], [33.3, 66.7]))
for b in range(3):
    mm = m & (q == b)
    print(f"U6 val top-1 hit rate, pre-cutoff scale tercile {b}: actual {hit[mm].mean():.4f} "
          f"expected {exp1[mm].mean():.4f} gap {hit[mm].mean() - exp1[mm].mean():+.4f} (n={mm.sum():,})", flush=True)
