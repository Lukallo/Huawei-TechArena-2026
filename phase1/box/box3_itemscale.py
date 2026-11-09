#!/usr/bin/env python3
"""box3 pre-test (Fable R1 H5, never run): is there a reliable per-item utility SCALE (or appeal) beyond unit-norm taste?

Users split in halves A/B (hash). Signed observed-only ALS (L1 recipe: clicks +1 w1, skips -A wWS, ridge LAM, K16, svd init)
fitted on each half's cells before C2 -> item vectors Q_A, Q_B. User vectors for the OTHER half folded in against them from
that half's own cells before C2. Scored: clicked events of days 2-3 (C2 <= t < C4) of each half, cos(u, v) on the 8..16-d
unit sphere, per-event softmax with a global beta (1-d MLE). Per item:
  g_scale = sum beta * (y - p) * (cos - event mean cos)   (score of log s_i at s_i = 1)
  g_app   = sum (y - p)                                  (score of an additive item appeal)
Two estimates per item (events of B scored with Q_A, events of A scored with Q_B) have independent noise; their correlation
over items (with a shuffled-item null) measures how reliable a per-item scale / appeal is.
"""
import os
import time

import numpy as np
import scipy.sparse as sp
from scipy.sparse.linalg import svds

t0 = time.time()
K, A, LAM, WS, SW = 16, 0.3, 3.0, 0.1, 15
NU, NI = 54456, 50000; C4 = 1737676800; C2 = C4 - 2 * 86400
T = np.load("data/train.npz")
r_ev, r_user, r_item, r_click = T["r_ev"], T["r_user"], T["r_item"], T["r_click"]
e_user, e_ts, h_off, h_item, h_ts = T["e_user"], T["e_ts"], T["h_off"], T["h_item"], T["h_ts"]
half = ((np.arange(NU, dtype=np.int64) * 2654435761) % 2**32) % 2


def cells(cut, users_mask):
    pre = (e_ts < cut)[r_ev] & users_mask[r_user]
    cu, ci, cc = r_user[pre], r_item[pre], r_click[pre]
    hu = np.repeat(e_user, np.diff(h_off)); hk = (h_ts < cut) & users_mask[hu]
    pos = np.unique(np.r_[hu[hk].astype(np.int64) * NI + h_item[hk], cu[cc == 1].astype(np.int64) * NI + ci[cc == 1]])
    skp = np.unique(cu[cc == 0].astype(np.int64) * NI + ci[cc == 0]); skp = skp[~np.isin(skp, pos)]
    U = np.r_[pos // NI, skp // NI].astype(np.int32); I = np.r_[pos % NI, skp % NI].astype(np.int32)
    Tt = np.r_[np.ones(len(pos)), -A * np.ones(len(skp))]; Wt = np.r_[np.ones(len(pos)), WS * np.ones(len(skp))]
    return U, I, Tt, Wt


def solve(Wm, WTm, F, n):
    Z = (F[:, :, None] * F[:, None, :]).reshape(len(F), -1)
    G = np.asarray(Wm @ Z).reshape(n, F.shape[1], F.shape[1]); b = np.asarray(WTm @ F)
    G[:, np.arange(F.shape[1]), np.arange(F.shape[1])] += LAM
    return np.linalg.solve(G, b[:, :, None])[:, :, 0]


def fit(U, I, Tt, Wt):
    Wu = sp.csr_matrix((Wt, (U, I)), shape=(NU, NI)); WTu = sp.csr_matrix((Wt * Tt, (U, I)), shape=(NU, NI))
    Wi, WTi = Wu.T.tocsr(), WTu.T.tocsr()
    _, sv, vt = svds(WTu.astype(np.float64), k=K, random_state=0); Q = vt.T * np.sqrt(sv)[None, :]
    for _ in range(SW):
        P = solve(Wu, WTu, Q, NU); Q = solve(Wi, WTi, P, NI)
    return Q


def foldin(Q, U, I, Tt, Wt):
    Wu = sp.csr_matrix((Wt, (U, I)), shape=(NU, NI)); WTu = sp.csr_matrix((Wt * Tt, (U, I)), shape=(NU, NI))
    return solve(Wu, WTu, Q, NU)


unit = lambda X: X / (np.linalg.norm(X, axis=1, keepdims=True) + 1e-9)
cA, cB = cells(C2, half == 0), cells(C2, half == 1)
QA, QB = fit(*cA), fit(*cB); print(f"fits [{time.time()-t0:.0f}s]", flush=True)
PB_on_A = foldin(QA, *cB); PA_on_B = foldin(QB, *cA)       # users of B against Q_A, users of A against Q_B
# scored events: days 2-3, clicked, each half
ev_rows = np.argsort(r_ev, kind="stable").reshape(-1, 10)
evs = np.flatnonzero((e_ts >= C2) & (e_ts < C4))
R = ev_rows[evs]; Y = r_click[R].astype(float); clicked = Y.sum(1) == 1
evs, R, Y = evs[clicked], R[clicked], Y[clicked]
eu = e_user[evs]; it = r_item[R]


def score(mask, P, Q):
    u = unit(P[eu[mask]]); v = unit(Q)[it[mask]]
    c = np.einsum("ek,ejk->ej", u, v); y = Y[mask]
    best = None
    for b in np.arange(1, 15, 0.25):
        z = b * c; z -= z.max(1, keepdims=True); p = np.exp(z); p /= p.sum(1, keepdims=True)
        ll = np.log((p * y).sum(1)).sum()
        if best is None or ll > best[0]:
            best = (ll, b, p)
    _, b, p = best
    gs = b * (y - p) * (c - c.mean(1, keepdims=True)); ga = y - p
    ii = it[mask].ravel()
    return b, np.bincount(ii, gs.ravel(), NI), np.bincount(ii, ga.ravel(), NI), np.bincount(ii, minlength=NI), c, y


mB = half[eu] == 1; mA = half[eu] == 0
bB, gsB, gaB, nB, cBv, yB = score(mB, PB_on_A, QA)          # B events, A items
bA, gsA, gaA, nA, cAv, yA = score(mA, PA_on_B, QB)          # A events, B items


def wauc(c, y):
    pos = (c * y).sum(1, keepdims=True); return float(((c < pos).sum(1) + 0.5 * ((c == pos).sum(1) - 1)).mean() / 9)


print(f"beta B-events {bB:.2f} (within {wauc(cBv, yB):.4f}), A-events {bA:.2f} (within {wauc(cAv, yA):.4f}); events {mB.sum()}/{mA.sum()}")
rng = np.random.default_rng(0)
for nmin in (5, 15, 30):
    ok = (nA >= nmin) & (nB >= nmin)
    for name, a, b in [("scale", gsA, gsB), ("appeal", gaA, gaB)]:
        za, zb = a[ok] / np.sqrt(nA[ok]), b[ok] / np.sqrt(nB[ok])
        r = np.corrcoef(za, zb)[0, 1]
        null = [np.corrcoef(za, rng.permutation(zb))[0, 1] for _ in range(200)]
        print(f"items with >= {nmin} shows per half ({ok.sum()}): {name:6s} split-half r {r:+.4f}  null sd {np.std(null):.4f}  z {r/np.std(null):+.1f}")
print(f"done [{time.time()-t0:.0f}s]")

# ---- control for estimation precision / popularity: residualise each estimate on count splines (counts from all users < C2)
pre = (e_ts < C2)[r_ev]
i_imp = np.bincount(r_item[pre], minlength=NI).astype(float); i_clk = np.bincount(r_item[pre], weights=r_click[pre], minlength=NI)
hu_ = np.repeat(e_user, np.diff(h_off)); hk = h_ts < C2
i_h = np.bincount(h_item[hk], minlength=NI).astype(float)
cA_clk = np.bincount(cA[1][cA[2] > 0], minlength=NI).astype(float); cB_clk = np.bincount(cB[1][cB[2] > 0], minlength=NI).astype(float)


def basis(idx):
    cols = [np.ones(idx.sum())]
    for v in (i_imp, i_clk, i_h, cA_clk, cB_clk, nA.astype(float), nB.astype(float)):
        lv = np.log1p(v[idx]); cols += [lv, lv ** 2, lv ** 3]
    return np.column_stack(cols)


for nmin in (5, 15, 30):
    ok = (nA >= nmin) & (nB >= nmin); X = basis(ok)
    for name, a, b in [("scale", gsA, gsB), ("appeal", gaA, gaB)]:
        za, zb = a[ok] / np.sqrt(nA[ok]), b[ok] / np.sqrt(nB[ok])
        ra = za - X @ np.linalg.lstsq(X, za, rcond=None)[0]; rb = zb - X @ np.linalg.lstsq(X, zb, rcond=None)[0]
        r = np.corrcoef(ra, rb)[0, 1]; null = [np.corrcoef(ra, rng.permutation(rb))[0, 1] for _ in range(200)]
        print(f"COUNT-CONTROLLED >= {nmin} ({ok.sum()}): {name:6s} r {r:+.4f}  null sd {np.std(null):.4f}  z {r/np.std(null):+.1f}")
