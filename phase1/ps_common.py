#!/usr/bin/env python3
"""Shared setup for the paradigm-shift batteries (issue #23): pre-cutoff events as (n, 10) blocks, optional
re-simulated labels, 2-fold cross-fitted taste and the within-slate fitting helpers.

Mode comes from PS_MODE (real | null | hetero, default real), the fold/simulation seed from PS_SEED (default 7).
"""
import os
import sys

MODE = os.environ.get("PS_MODE", sys.argv[1] if len(sys.argv) > 1 else "real")

import numpy as np  # noqa: E402
from scipy.optimize import minimize  # noqa: E402
from sklearn.metrics import roc_auc_score  # noqa: E402

import slate_common as S  # noqa: E402

P, T, c, F32, D = S.P, S.T, S.c, S.F32, S.D
NU, NI, Vu = S.NU, S.NI, S.Vu
rng = np.random.default_rng(int(os.environ.get("PS_SEED", 7)))
log = P.log


def softmax(z):
    e = np.exp(z - z.max(1, keepdims=True)); return e / e.sum(1, keepdims=True)


def gumbel_argmax(z):
    return (z - np.log(-np.log(rng.random(z.shape)))).argmax(1)


def corr_resid(a, b, X):
    """Pearson correlation of a and b after regressing both on the columns of X (plus intercept)."""
    X = np.column_stack([np.ones(len(a)), X])
    ra = a - X @ np.linalg.lstsq(X, a, rcond=None)[0]; rb = b - X @ np.linalg.lstsq(X, b, rcond=None)[0]
    return float(np.corrcoef(ra, rb)[0, 1]), float(np.mean(ra * rb))


# ---------------------------------------------------------------- pre-cutoff events as (n, 10) blocks
rows_by_ev = np.argsort(T["r_ev"], kind="stable").reshape(-1, 10)
pre = np.where(T["e_ts"] < c)[0]
IT = T["r_item"][rows_by_ev[pre]]; YL = T["r_click"][rows_by_ev[pre]].astype(np.int8); EU = T["e_user"][pre]
H, _, _ = P.padded_hist(T, pre)
REP = (H[:, None, :] == IT[:, :, None]).any(2).astype(F32)
k0 = np.searchsorted(P.L_ts, P.T0)
WU, WI = P.L_u[:k0].copy(), P.L_i[:k0].copy()          # warm-up clicks (no slates, taste evidence only)
log(f"{MODE}: {len(pre):,} pre-cutoff events, {len(WU):,} warm-up clicks")

if MODE != "real":
    U0 = S.MK / np.maximum(np.linalg.norm(S.MK, axis=1, keepdims=True), 1e-9)
    nrm = np.ones(NU, F32) if MODE == "null" else np.sqrt(rng.chisquare(D, NU) / D).astype(F32)
    Ut = (U0 * nrm[:, None]).astype(F32); BETA, GAM = 4.7, 0.3
    pop = np.bincount(T["r_item"], minlength=NI) / len(T["r_item"])
    for s in range(0, len(WU), 500_000):                # warm-up: forced choice among 10 popularity-sampled items
        Cw = rng.choice(NI, size=(min(500_000, len(WU) - s), 10), p=pop)
        WI[s:s + len(Cw)] = Cw[np.arange(len(Cw)), gumbel_argmax(BETA * np.einsum("nkd,nd->nk", Vu[Cw], Ut[WU[s:s + len(Cw)]]))]
    hasc = YL.max(1) == 1                               # same slates, same has-click flag, clicked item re-drawn
    k = gumbel_argmax(BETA * np.einsum("nkd,nd->nk", Vu[IT], Ut[EU]) + GAM * REP)
    YL = np.zeros_like(YL); YL[np.where(hasc)[0], k[hasc]] = 1

# ---------------------------------------------------------------- cross-fitted taste
fw = rng.integers(0, 2, len(WU)); fe = rng.integers(0, 2, len(pre))


def taste(f):
    """Unit taste direction from fold f: clicked items minus the pipeline's skip weight times skipped items."""
    m = fw == f; me = fe == f
    uu = np.concatenate([WU[m], np.repeat(EU[me], 10)])
    ii = np.concatenate([WI[m], IT[me].ravel()])
    ww = np.concatenate([np.ones(m.sum()), np.where(YL[me].ravel() == 1, 1.0, -S.wsk)])
    Q = np.stack([np.bincount(uu, weights=ww * Vu[ii, d], minlength=NU) for d in range(D)], 1)
    n = np.bincount(WU[m], minlength=NU) + np.bincount(EU[me], weights=YL[me].sum(1), minlength=NU)
    return (Q / np.maximum(np.linalg.norm(Q, axis=1, keepdims=True), 1e-9)).astype(F32), n


UA, nA = taste(0); UB, nB = taste(1)
Uo = np.where((fe == 0)[:, None], UB[EU], UA[EU])    # each event is scored with the OTHER fold's taste
TT = np.einsum("nkd,nd->nk", Vu[IT], Uo).astype(F32)
CE = (YL.max(1) == 1) & (np.abs(Uo).sum(1) > 0)        # clicked events whose user has other-fold taste
ncl = np.bincount(EU[CE], minlength=NU)


def fit_global(m):
    """Within-slate conditional logit u = s*t + g*rep on events m; returns (s, g)."""
    t, r, y = TT[m], REP[m], YL[m]

    def f(th):
        p = softmax(th[0] * t + th[1] * r)
        ll = (np.log(p + 1e-30) * y).sum()
        return -ll, -np.array([((y - p) * t).sum(), ((y - p) * r).sum()])
    return minimize(f, [3.0, 0.3], jac=True, method="L-BFGS-B").x


s0, g0 = fit_global(CE)
log(f"global within-slate scale s={s0:.3f} (cross-fit taste, so below the true beta), repeat g={g0:.3f}")


def user_scale(m, prior=0.5, iters=10):
    """Per-user MAP multiplier of the taste term on events m; returns (theta, precision)."""
    t, r, y, g = TT[m], REP[m], YL[m], EU[m]
    th = np.full(NU, s0)
    for _ in range(iters):
        p = softmax(th[g][:, None] * t + g0 * r); et = (p * t).sum(1)
        gr = np.bincount(g, (y * t).sum(1) - et, NU) - prior * (th - s0)
        hs = np.bincount(g, (p * t * t).sum(1) - et ** 2, NU) + prior
        th += gr / hs
    return th, hs


def item_param(m, kind, prior=1.0, iters=6):
    """Per-item multiplier (kind='scale') or additive bias (kind='bias') on events m, diagonal Newton."""
    t, r, y, ii = TT[m], REP[m], YL[m], IT[m]
    th = np.full(NI, 1.0 if kind == "scale" else 0.0); base = th.copy()
    for _ in range(iters):
        z = (s0 * th[ii] * t if kind == "scale" else s0 * t + th[ii]) + g0 * r
        p = softmax(z); x = s0 * t if kind == "scale" else np.ones_like(t)
        gr = np.bincount(ii.ravel(), ((y - p) * x).ravel(), NI) - prior * (th - base)
        hs = np.bincount(ii.ravel(), (p * (1 - p) * x * x).ravel(), NI) + prior
        th += gr / hs
    return th, np.bincount(ii.ravel(), y.ravel(), NI)


