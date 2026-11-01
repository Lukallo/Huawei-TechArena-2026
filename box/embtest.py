#!/usr/bin/env python3
"""Fable H2 pre-test for ideas A1 / A2 / A4: item fine-tune variants at the day-4 cutoff, scored on clicked day-4
first events by cos(sphere8(history mean), sphere8(candidate)). Pass: within >= 0.788 and rho_within vs the
production fine-tune (sphere8(FT), same K) <= 0.93.

  VARIANT=ref|oo|cat|pw K_SVD=14 DATA_DIR=box/work/emb FT_LOGW=0.3 FT_EPOCHS=16 python box/embtest.py
    ref  production finetune_log (cached by pipeline.get_ft in DATA_DIR)
    oo   A1: 11-way softmax with a learned outside logit; no-click slates join as outside-option examples
    cat  A2: clicked item vs 9 catalogue-uniform negatives (instead of the 9 shown)
    pw   A4: within-slate pairwise logistic (clicked > each of the 9 shown)
  Writes DATA_DIR/emb_{VARIANT}_k{K}.npy (raw K-dim vectors) and DATA_DIR/embtest_{VARIANT}_k{K}.json.
"""
import json
import os
import sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import sys

import numpy as np
import scipy.sparse as sp
from scipy.sparse.linalg import svds

sys.argv = sys.argv[:1]
import pipeline as P  # noqa: E402
from mf import Adam, _scatter  # noqa: E402

F32 = np.float32; VAR = os.environ.get("VARIANT", "ref"); INIT = os.environ.get("INIT", "svd")
EP = int(os.environ.get("EP", 0)) or None; LW = os.environ.get("LW"); TAG = os.environ.get("TAG", "")
 NI, NU, T = P.NI, P.NU, P.T
c = int(P.T0 + 4 * P.DAY); K = P.K_SVD; log = P.log


def svd_init():
    k = np.searchsorted(P.L_ts, c)
    lk, lc, _ = P.count_keys(P.L_u[:k].astype(np.int64) * P.NI + P.L_i[:k])
    X = sp.csr_matrix((np.ones(len(lk), F32) + np.log(lc), ((lk // NI), (lk % NI))), shape=(NU, NI))
    rn = np.asarray(X.sum(1)).ravel(); X = sp.diags(1 / np.power(np.maximum(rn, 1), P.SVD_ROW)) @ X
    cn = np.asarray(X.sum(0)).ravel(); X = X @ sp.diags(1 / np.power(np.maximum(cn, 1), P.SVD_COL))
    _, s_, Vt_ = svds(X.astype(np.float64), k=K, random_state=0)
    Ve = (Vt_.T * np.sqrt(s_)).astype(F32)
    return Ve / (np.linalg.norm(Ve, axis=1, keepdims=True) + 1e-9)


def fit_variant(Vn, epochs=EP or P.FT_EPOCHS, batch=20_000, lr=0.003, reg=1e-4, scale=3.0, logw=float(LW) if LW else P.FT_LOGW, seed=0):
    """softmax_ft.finetune_log with the example population / negatives / loss changed per VARIANT."""
    rng = np.random.default_rng(seed)
    k = np.searchsorted(P.L_ts, c)
    cu, ci = P.L_u[:k].astype(np.int64), P.L_i[:k].astype(np.int64)
    A = sp.csr_matrix((np.ones(k, F32), (cu, ci)), shape=(NU, NI)); A.sum_duplicates()
    nclk = np.asarray(A.sum(1)).ravel().astype(F32)
    o = np.argsort(T["r_ev"], kind="stable")
    items_by_ev = T["r_item"][o].reshape(-1, 10); y_by_ev = T["r_click"][o].reshape(-1, 10)
    has = y_by_ev.max(1) == 1
    tr = np.where((T["e_ts"] < c) & has)[0]; tr = tr[nclk[T["e_user"][tr]] >= 2]
    nc = np.where((T["e_ts"] < c) & ~has)[0]; nc = nc[nclk[T["e_user"][nc]] >= 1] if VAR == "oo" else nc[:0]
    m = (T["r_click"] == 1) & (T["r_ts"] < c)
    skey = np.unique((T["r_user"][m].astype(np.int64) * NI + T["r_item"][m]) * 100000 + (T["r_ts"][m] // 60) % 100000)
    lkey = (cu * NI + ci) * 100000 + (P.L_ts[:k] // 60) % 100000
    lm = ~np.isin(lkey, skey) & (nclk[cu] >= 2)
    imp = np.bincount(T["r_item"][T["r_ts"] < c], minlength=NI).astype(np.float64); imp_cdf = np.cumsum(imp) / imp.sum()
    cand = np.r_[items_by_ev[tr], items_by_ev[nc]]
    pos = np.r_[y_by_ev[tr].argmax(1), np.full(len(nc), 10)]            # 10 = outside option (oo only)
    s_user = np.r_[T["e_user"][tr], T["e_user"][nc]]
    l_user, l_item = cu[lm], ci[lm]
    log(f"  {VAR}: {len(tr):,} clicked slates, {len(nc):,} no-click slates, {lm.sum():,} click-log examples")
    V = (Vn * scale).astype(F32).copy(); b = np.zeros((NI, 1), F32); c0 = np.zeros((1, 1), F32)
    opt = Adam([V, b, c0], lr)
    ns, nl = len(cand), len(l_item); d = V.shape[1]
    for ep in range(epochs):
        kind = np.r_[np.zeros(ns, np.int8), np.ones(nl, np.int8)]; idx = np.r_[np.arange(ns), np.arange(nl)]
        perm = rng.permutation(len(idx)); kind, idx = kind[perm], idx[perm]; tot = 0.0
        for s in range(0, len(idx), batch):
            kk, ii = kind[s:s + batch], idx[s:s + batch]; si, li = ii[kk == 0], ii[kk == 1]
            C = np.concatenate([cand[si], np.zeros((len(li), 10), cand.dtype)])
            ps = np.concatenate([pos[si], np.zeros(len(li), np.int64)])
            if len(li):
                C[len(si):, 0] = l_item[li]
                C[len(si):, 1:] = np.minimum(np.searchsorted(imp_cdf, rng.random((len(li), 9))), NI - 1)
            slate = np.r_[np.ones(len(si), bool), np.zeros(len(li), bool)]
            if VAR == "cat":                                           # clicked first, 9 catalogue-uniform negatives
                sc = np.flatnonzero(slate)
                C[sc, 0] = C[sc, ps[sc]]; C[sc, 1:] = rng.integers(0, NI, (len(sc), 9)); ps[sc] = 0
            w = np.r_[np.ones(len(si), F32), np.full(len(li), logw, F32)]
            users = np.r_[s_user[si], l_user[li]]
            clicked = ps < 10
            excl = np.where(clicked, C[np.arange(len(C)), np.minimum(ps, 9)], 0).astype(np.int64)
            B = len(users); Ar = A[users]
            n = np.maximum(nclk[users] - clicked, 1)[:, None]
            q = (np.asarray(Ar @ V, dtype=F32) - V[excl] * clicked[:, None]) / n
            Vc = V[C]
            z = np.einsum("bd,bkd->bk", q, Vc) + b[C, 0]
            if VAR == "oo":
                zz = np.c_[z, np.full(B, c0[0, 0], F32)]
                zz -= zz.max(1, keepdims=True); p = np.exp(zz); p /= p.sum(1, keepdims=True)
                tot -= (w * np.log(p[np.arange(B), ps] + 1e-9)).sum()
                g = p; g[np.arange(B), ps] -= 1; g *= (w / B)[:, None]
                gc0 = np.array([[g[:, 10].sum()]], F32); g = g[:, :10]
            elif VAR == "pw":
                zp = z[np.arange(B), ps][:, None]; dlt = z - zp            # loss sum_j log(1+exp(z_j - z_pos))
                sg = 1 / (1 + np.exp(-dlt)); sg[np.arange(B), ps] = 0
                tot += (w * np.log1p(np.exp(np.minimum(dlt, 30))).sum(1) - w * np.log(2)).sum() / 9
                g = sg / 9; g[np.arange(B), ps] = -g.sum(1); g *= (w / B)[:, None]; gc0 = np.zeros((1, 1), F32)
            else:
                z -= z.max(1, keepdims=True); p = np.exp(z); p /= p.sum(1, keepdims=True)
                tot -= (w * np.log(p[np.arange(B), ps] + 1e-9)).sum()
                g = p; g[np.arange(B), ps] -= 1; g *= (w / B)[:, None]; gc0 = np.zeros((1, 1), F32)
            g = g.astype(F32)
            gq = np.einsum("bk,bkd->bd", g, Vc) / n
            gV = _scatter(C.ravel(), (g[:, :, None] * q[:, None, :]).reshape(-1, d), NI)
            gV += np.asarray(Ar.T @ gq, dtype=F32)
            gV -= _scatter(excl[clicked], gq[clicked], NI)
            gV += (reg / B) * V * (np.bincount(C.ravel(), minlength=NI)[:, None] > 0)
            gb = np.bincount(C.ravel(), weights=g.ravel(), minlength=NI).astype(F32)[:, None]
            opt.step([gV, gb, gc0])
        log(f"    {VAR} epoch {ep + 1}/{epochs}: loss {tot / (ns + logw * nl):.4f}  c0 {c0[0, 0]:+.3f}")
    return V


def sphere8(V):
    Vc = V - V.mean(0); W = Vc @ np.linalg.svd(Vc, full_matrices=False)[2][:8].T
    return (W / (np.linalg.norm(W, axis=1, keepdims=True) + 1e-9)).astype(F32)


def score(S):
    """cos(mean sphere vector of the event's history, candidate) on clicked day-4 first events."""
    ev = P.first_events(c, P.T0 + 7 * P.DAY)
    o = np.argsort(T["r_ev"], kind="stable"); items = T["r_item"][o].reshape(-1, 10)[ev]; y = T["r_click"][o].reshape(-1, 10)[ev]
    keep = y.max(1) == 1; ev, items, y = ev[keep], items[keep], y[keep]
    H, _, ln = P.padded_hist(T, ev)
    hv = np.where((H >= 0)[:, :, None], S[np.maximum(H, 0)], 0).sum(1)
    hv /= np.linalg.norm(hv, axis=1, keepdims=True) + 1e-9
    sc = np.einsum("bd,bkd->bk", hv, S[items])
    return sc, y


def within(sc, y):
    s1 = sc[y == 1][:, None]
    return float((((sc < s1).sum(1) + 0.5 * ((sc == s1).sum(1) - 1)) / 9).mean())


def rho(a, b):
    from scipy.stats import rankdata
    ra = np.apply_along_axis(rankdata, 1, a); rb = np.apply_along_axis(rankdata, 1, b)
    ra -= ra.mean(1, keepdims=True); rb -= rb.mean(1, keepdims=True)
    den = np.sqrt((ra ** 2).sum(1) * (rb ** 2).sum(1)); ok = den > 0
    return float(((ra * rb).sum(1)[ok] / den[ok]).mean())


Vn = svd_init()
Vref, _ = P.get_ft(c, Vn)                                              # production fine-tune (cached per DATA_DIR)
if INIT == "rand":                                                  # decorrelate: random unit init, same scale
    Vi = np.random.default_rng(1).standard_normal(Vn.shape).astype(F32); Vi /= np.linalg.norm(Vi, axis=1, keepdims=True)
elif INIT == "svdrot":                                              # SVD init with a different normalisation (r0.5 c0.5)
    P.SVD_ROW, P.SVD_COL = 0.5, 0.5; Vi = svd_init()
else:
    Vi = Vn
V = Vref if VAR == "ref" else fit_variant(Vi)
VAR = VAR + TAG
np.save(f"{P.DATA}/emb_{VAR}_k{K}.npy", V)
sc, y = score(sphere8(V)); sr, _ = score(sphere8(Vref))
res = dict(variant=VAR, K=K, n_events=int(len(y)), within=within(sc, y), within_ref=within(sr, y), rho_vs_ref=rho(sc, sr))
res["pass"] = bool(res["within"] >= 0.788 and res["rho_vs_ref"] <= 0.93)
json.dump(res, open(f"{P.DATA}/embtest_{VAR}_k{K}.json", "w"))
log(f"EMBTEST {res}")
