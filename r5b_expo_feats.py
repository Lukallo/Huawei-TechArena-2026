#!/usr/bin/env python3
"""Exposure-space features for any cutoff, ready to drop into pipeline.build() (round 5b).

The slate sampler shows each user items from a ~19-D latent "exposure space", and real clicks also depend on the
user-item affinity in that space (fresh-candidate within-event AUC 0.56, twin 0.50; +0.005 standalone global).
Everything here is label-free: the impression matrix (which items were shown to whom), as of cutoff c, plus
optionally the target events' own slates (transductive; eval slates are given at prediction time).

  exposure_feats(T, c, rows, extra_events=None, k=24) -> dict of float32 arrays aligned with `rows`
Blocks of factors (1-4, 5-8, 9-12, 13-16, 17-23) let the GBDT learn the per-factor weights the bilinear fit found
(positive, decaying with factor index); factor 0 is popularity and carries nothing.

  VAL_DAY=4 python r5b_expo_feats.py     # residual stack test of the block features on tsf_k20
"""
import os

import numpy as np
import scipy.sparse as sp
from scipy.sparse.linalg import svds

NU, NI = 54456, 50000
F32 = np.float32
BLOCKS = ((1, 5), (5, 9), (9, 13), (13, 17), (17, 24), (1, 17))


def _unit(A):
    return A / (np.linalg.norm(A, axis=-1, keepdims=True) + 1e-9)


def exposure_feats(T, c, rows, extra_events=None, k=24, pw=0.5, damp=50.0):
    r_ts = T["e_ts"][T["r_ev"]]
    m = r_ts < c
    if extra_events is not None:
        m = m | np.isin(T["r_ev"], extra_events)
    ru, ri = T["r_user"][m].astype(np.int64), T["r_item"][m].astype(np.int64)
    key = np.unique(ru * NI + ri); Lu, Li = key // NI, key % NI
    M = sp.csr_matrix((np.ones(len(Lu), F32), (Lu, Li)), shape=(NU, NI))
    r = np.asarray(M.sum(1)).ravel(); cc = np.asarray(M.sum(0)).ravel()
    Mn = sp.diags(1 / np.maximum(r, 1) ** pw) @ M @ sp.diags(1 / np.maximum(cc, 1) ** pw)
    _, s, Vt = svds(Mn.astype(np.float64), k=k, random_state=0)
    o = np.argsort(-s); Fi = _unit(Vt[o].T * np.sqrt(s[o])).astype(F32)
    nimp = np.bincount(ru, minlength=NU).astype(F32)
    P = np.zeros((NU, k), F32); np.add.at(P, ru, Fi[ri])
    P /= np.maximum(nimp, 1)[:, None]                       # mean exposure factor over all impressions
    u, it = T["r_user"][rows].astype(np.int64), T["r_item"][rows].astype(np.int64)
    F = {}
    eu, fi = P[u], Fi[it]
    for a, b in BLOCKS:
        v = (eu[:, a:b] * fi[:, a:b]).sum(1)
        vv = v.reshape(-1, 10)
        F[f"ex{a}_{b}"] = v.astype(F32)
        F[f"ex{a}_{b}_dmax"] = (vv - vv.max(1, keepdims=True)).ravel().astype(F32)
        F[f"ex{a}_{b}_rk"] = vv.argsort(1).argsort(1).ravel().astype(F32)
    full = (eu[:, 1:] * fi[:, 1:]).sum(1) / (np.linalg.norm(eu[:, 1:], axis=1) + 1e-9)
    F["ex_cos"] = full.astype(F32)
    for j in range(1, 17):                                  # per-factor products: the GBDT can learn the diagonal of A
        F[f"exd{j}"] = (eu[:, j] * fi[:, j] * np.sqrt(k)).astype(F32)
    F["ex_unorm"] = np.linalg.norm(eu[:, 1:17], axis=1).astype(F32)
    F["ex_nimp"] = np.log1p(nimp[u]).astype(F32)
    return F


if __name__ == "__main__":
    import lightgbm as lgb
    from sklearn.metrics import roc_auc_score as AUC
    DAY, T0 = 86400, 1737331200; c = T0 + int(os.environ.get("VAL_DAY", 4)) * DAY
    T = dict(np.load("data/train.npz"))
    R = np.load("data/pt2tsf20_Rva.npy"); y = np.load("data/pt2tsf20_yva.npy").astype(np.float64)
    X = np.load("data/pt2tsf20_Xva.npy").astype(F32); base = np.load("data/pt2tsf20_pva_lgb.npy")
    vev = np.unique(T["r_ev"][R])
    arms = {"none": {}, "blocks_trans": exposure_feats(T, c, R, vev)}
    z = np.load(os.environ.get("BILF", "data/r5b_bilin_val_t24.npz")); pos = np.empty(R.max() + 1, np.int64); pos[z["rows"].ravel()] = np.arange(z["rows"].size)
    bv = z["bil"].ravel()[pos[R]].reshape(-1, 10)
    arms["bil_trans"] = {"bil": bv.ravel().astype(F32), "bil_dmax": (bv - bv.max(1, keepdims=True)).ravel().astype(F32),
                         "bil_rk": bv.argsort(1).argsort(1).ravel().astype(F32), "bil_p": z["pv"].ravel()[pos[R]].astype(F32)}
    arms["blocks_trans+bil_trans"] = {**arms["blocks_trans"], **arms["bil_trans"]}
    del arms["blocks_trans"]
    logit = lambda p: np.log(np.clip(p, 1e-7, 1 - 1e-7) / (1 - np.clip(p, 1e-7, 1 - 1e-7)))
    users = T["r_user"][R].astype(np.int64); fold = (users * 2654435761 % 1000003) % 2
    prm = dict(objective="binary", learning_rate=0.02, num_leaves=31, min_data_in_leaf=500, feature_fraction=0.5,
               bagging_fraction=0.8, bagging_freq=1, lambda_l2=10, verbose=-1, num_threads=int(os.environ.get("N_THREADS", 12)))
    z0 = logit(base); out = {}
    for a, Fd in arms.items():
        Xa = np.column_stack([X] + [Fd[k][:, None] for k in sorted(Fd)]) if Fd else X
        zz = np.empty(len(y))
        for f in (0, 1):
            tr, te = fold != f, fold == f
            mdl = lgb.train(prm, lgb.Dataset(Xa[tr], y[tr], init_score=z0[tr]), 300)
            zz[te] = mdl.predict(Xa[te], raw_score=True) + z0[te]
        out[a] = zz; print(f"  {a:24s} residual global {AUC(y, zz):.5f}", flush=True)
    uu, inv = np.unique(users, return_inverse=True); rng = np.random.default_rng(0)
    wts = [np.bincount(rng.integers(0, len(uu), len(uu)), minlength=len(uu))[inv] for _ in range(100)]
    for a in list(arms)[1:]:
        d = [AUC(y, out[a], sample_weight=w) - AUC(y, out["none"], sample_weight=w) for w in wts]
        print(f"{a:24s} vs none: {np.mean(d):+.5f} [{np.percentile(d, 2.5):+.5f}, {np.percentile(d, 97.5):+.5f}]")
