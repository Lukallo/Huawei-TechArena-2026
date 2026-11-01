#!/usr/bin/env python3
"""Q15 gate columns: Q11's 38 exposure columns rebuilt on a global impression basis, VAL_DAY=4 rows of pt2tsf20_Rva.
Basis for user fold f (hash as expo_globalf.py / r6b_gate): SVD (k=24, pw 0.5) of every train impression row EXCEPT
the post-c4 rows of fold-f users, plus all val target slates (the scored slates). A fold-f user's columns use the
fold-f basis. e_u is unchanged in definition: pre-c4 impressions + own slate, mapped through the new f_i.
Arm B: e_u + 0.6 * mean f of the user's pre-c4 clicked items (history entries with h_ts < c4).
Output data/r6b_q15_va.npz, columns gf_<Q11 name> and gfB_cos(_dmax).

LEAK NOTE: the basis uses OTHER users' post-c4 impressions (labels never read); the scored user's own later slates
are excluded. This is Q15's design; Round 6's brief allows only pre-cutoff impressions + the scored slate, so the
result is reported with that flag.
"""
import time

import numpy as np
import scipy.sparse as sp
from scipy.sparse.linalg import svds

from r5b_expo import BLOCKS

NU, NI, K = 54456, 50000, 24
T0, DAY = 1737331200, 86400; C4 = T0 + 4 * DAY
F32 = np.float32
unit = lambda A: A / (np.linalg.norm(A, axis=-1, keepdims=True) + 1e-9)
t0 = time.time(); say = lambda *x: print(f"[{time.time() - t0:5.0f}s]", *x, flush=True)


def basis(su, si, pw=0.5):
    key = np.unique(su * NI + si)
    M = sp.csr_matrix((np.ones(len(key), F32), (key // NI, key % NI)), shape=(NU, NI)); del key
    r = np.asarray(M.sum(1)).ravel(); cc = np.asarray(M.sum(0)).ravel()
    Mn = sp.diags(1 / np.maximum(r, 1) ** pw) @ M @ sp.diags(1 / np.maximum(cc, 1) ** pw)
    _, s, Vt = svds(Mn.astype(np.float64), k=K, random_state=0)
    o = np.argsort(-s); return unit(Vt[o].T * np.sqrt(s[o])).astype(F32)


def cols(Fi, bu, bi, tu, ti, cm=None):
    """Q11 column definitions (r5b_expo.exposure_feats lines after the SVD), on a given basis."""
    nb = np.bincount(bu, minlength=NU).astype(F32)
    Pb = np.zeros((NU, K), F32); np.add.at(Pb, bu, Fi[bi])
    fi = Fi[ti]; own = fi.reshape(-1, 10, K).sum(1)
    eu = (Pb[tu] + np.repeat(own, 10, 0)) / (nb[tu] + 10)[:, None]
    F = {}
    for a, b in BLOCKS:
        v = (eu[:, a:b] * fi[:, a:b]).sum(1); vv = v.reshape(-1, 10)
        F[f"ex{a}_{b}"] = v.astype(F32)
        F[f"ex{a}_{b}_dmax"] = (vv - vv.max(1, keepdims=True)).ravel().astype(F32)
        F[f"ex{a}_{b}_rk"] = vv.argsort(1).argsort(1).ravel().astype(F32)
    F["ex_cos"] = ((eu[:, 1:] * fi[:, 1:]).sum(1) / (np.linalg.norm(eu[:, 1:], axis=1) + 1e-9)).astype(F32)
    cv = F["ex_cos"].reshape(-1, 10); F["ex_cos_dmax"] = (cv - cv.max(1, keepdims=True)).ravel().astype(F32)
    F["ex_unorm"] = np.linalg.norm(eu[:, 1:17], axis=1).astype(F32)
    F["ex_nimp"] = np.log1p(nb[tu]).astype(F32)
    for j in range(1, 17):
        F[f"exd{j}"] = (eu[:, j] * fi[:, j] * np.sqrt(K)).astype(F32)
    if cm is not None:  # arm B: click-augmented profile
        C = np.zeros((NU, K), F32); np.add.at(C, cm[0], Fi[cm[1]]); n = np.bincount(cm[0], minlength=NU)
        e2 = eu + 0.6 * (C / np.maximum(n, 1)[:, None])[tu]
        c2 = (e2[:, 1:] * fi[:, 1:]).sum(1) / (np.linalg.norm(e2[:, 1:], axis=1) + 1e-9)
        F["B_cos"] = c2.astype(F32); v = c2.reshape(-1, 10); F["B_cos_dmax"] = (v - v.max(1, keepdims=True)).ravel().astype(F32)
    return F


if __name__ == "__main__":
    T = np.load("data/train.npz"); r_ts = T["e_ts"][T["r_ev"]]
    Ru = T["r_user"].astype(np.int64); Ri = T["r_item"].astype(np.int64)
    R = np.load("data/pt2tsf20_Rva.npy"); u = Ru[R]; it = Ri[R]
    assert (r_ts[R] >= C4).all()
    pre = r_ts < C4; bu, bi = Ru[pre], Ri[pre]
    hev = np.repeat(np.arange(len(T["e_ts"])), np.diff(T["h_off"])); mh = T["h_ts"] < C4
    hk = np.unique(T["e_user"][hev[mh]].astype(np.int64) * NI + T["h_item"][mh]); del hev
    cm = (hk // NI, hk % NI)
    ufold = (np.arange(NU) * 2654435761 % 1000003) % 2
    # sanity: the production basis (pre-c4 + target slates) reproduces Q11's ex_cos
    Q11 = dict(np.load("data/r5l_q23_q11_va.npz"))
    Fp = basis(np.r_[bu, u], np.r_[bi, it])
    P = cols(Fp, bu, bi, u, it)
    say(f"production basis check: max |ex_cos - Q11| {np.abs(P['ex_cos'] - Q11['ex_cos']).max():.2e}"); del Fp, P
    out = None
    for f in (0, 1):
        keep = pre | (ufold[Ru] != f)
        Fi = basis(np.r_[Ru[keep], u], np.r_[Ri[keep], it]); del keep
        Ff = cols(Fi, bu, bi, u, it, cm)
        m = ufold[u] == f
        if out is None:
            out = {k: np.zeros(len(u), F32) for k in Ff}
        for k, v in Ff.items():
            out[k][m] = v[m]
        say(f"fold {f}: basis rows built, {m.sum():,} val rows")
    F = {f"gf_{k}" if not k.startswith("B_") else f"gf{k}": v for k, v in out.items()}
    np.savez("data/r6b_q15_va.npz", **F)
    y = np.load("data/pt2tsf20_yva.npy").astype(np.float64)
    from r5l_q26_resid import within_auc
    print(f"  ex_cos (Q11)   within {within_auc(y, Q11['ex_cos']):.5f}")
    print(f"  gf_ex_cos      within {within_auc(y, F['gf_ex_cos']):.5f}")
    print(f"  gfB_cos        within {within_auc(y, F['gfB_cos']):.5f}")
    say("wrote data/r6b_q15_va.npz")
