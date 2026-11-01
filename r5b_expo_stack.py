#!/usr/bin/env python3
"""Round 5b: the slate sampler's latent exposure space, as a click signal, through the full stack.

Fact found (r5b_dim*.py, r5b_expo_val.py): the impression matrix has ~19 replicable latent dims; real clicks on
FRESH candidates are ranked by exposure affinity e_u . f_i (within 0.559, twin 0.498), and it adds to 8-D taste.
Exposure factors = SVD of the normalised user x item impression matrix (every shown row, clicked or not, before the
cutoff; no labels used). Optionally the eval/val slates themselves are added (transductive, still label-free).

Residual LightGBM from init_score = logit(base) on the 141 pipeline features (+ arm features), 2-fold by user,
paired user bootstrap. Base = tsf_k20 single LightGBM (VAL_DAY=4).

  VAL_DAY=4 K_SVD=14 python r5b_expo_stack.py
"""
import os

import lightgbm as lgb
import numpy as np
import scipy.sparse as sp
from scipy.sparse.linalg import svds
from sklearn.metrics import roc_auc_score as AUC

NU, NI = 54456, 50000; DAY, T0 = 86400, 1737331200; c = T0 + 4 * DAY; F32 = np.float32
T = np.load("data/train.npz"); E = np.load("data/eval.npz")
R = np.load("data/pt2tsf20_Rva.npy"); y = np.load("data/pt2tsf20_yva.npy").astype(np.float64)
X = np.load("data/pt2tsf20_Xva.npy").astype(F32); base = np.load("data/pt2tsf20_pva_lgb.npy")
logit = lambda p: np.log(np.clip(p, 1e-7, 1 - 1e-7) / (1 - np.clip(p, 1e-7, 1 - 1e-7)))
rts = T["e_ts"][T["r_ev"]]
u, it = T["r_user"][R].astype(np.int64), T["r_item"][R].astype(np.int64)


def factors(extra_rows, k=24, pw=0.5):
    m = rts < c
    us = [T["r_user"][m]]; its = [T["r_item"][m]]
    if extra_rows:
        us += [u]; its += [it]                       # the target slates themselves (label-free)
    key = np.unique(np.concatenate(us).astype(np.int64) * NI + np.concatenate(its)); Lu, Li = key // NI, key % NI
    M = sp.csr_matrix((np.ones(len(Lu), F32), (Lu, Li)), shape=(NU, NI))
    r = np.asarray(M.sum(1)).ravel(); cc = np.asarray(M.sum(0)).ravel()
    Mn = sp.diags(1 / np.maximum(r, 1) ** pw) @ M @ sp.diags(1 / np.maximum(cc, 1) ** pw)
    U_, s, Vt = svds(Mn.astype(np.float64), k=k, random_state=0); o = np.argsort(-s)
    return (U_[:, o] * np.sqrt(s[o])).astype(F32), (Vt[o].T * np.sqrt(s[o])).astype(F32), r, key


def feats(tag, extra):
    Fu, Fi, nimp, key = factors(extra)
    F = {}
    seen = np.isin(u * NI + it, key) if not extra else None
    for nm, sl in (("all", slice(0, 24)), ("x1", slice(1, 24))):
        a = np.einsum("ij,ij->i", Fu[u, sl], Fi[it, sl])
        un = Fu[u, sl] / (np.linalg.norm(Fu[u, sl], axis=1, keepdims=True) + 1e-9)
        inn = Fi[it, sl] / (np.linalg.norm(Fi[it, sl], axis=1, keepdims=True) + 1e-9)
        cs = np.einsum("ij,ij->i", un, inn)
        for k2, v in ((f"ex_{nm}_dot", a), (f"ex_{nm}_cos", cs)):
            F[f"{tag}{k2}"] = v.astype(F32)
            vv = v.reshape(-1, 10)
            F[f"{tag}{k2}_dmax"] = (vv - vv.max(1, keepdims=True)).ravel().astype(F32)
            F[f"{tag}{k2}_rk"] = vv.argsort(1).argsort(1).ravel().astype(F32)
    F[f"{tag}ex_unorm"] = np.linalg.norm(Fu[u], axis=1).astype(F32)
    F[f"{tag}ex_n_imp"] = np.log1p(nimp[u]).astype(F32)
    return F


A = feats("", False)
B = feats("tr_", True)
arms = {"none": {}, "expo": A, "expo+transd": {**A, **B}}
users = u; fold = (users * 2654435761 % 1000003) % 2
prm = dict(objective="binary", learning_rate=0.02, num_leaves=31, min_data_in_leaf=500, feature_fraction=0.5,
           bagging_fraction=0.8, bagging_freq=1, lambda_l2=10, verbose=-1, num_threads=int(os.environ.get("N_THREADS", 12)))
z0 = logit(base); out = {}
n = len(y) // 10; Y = y.reshape(n, 10); hv = Y.max(1) > 0
for a, F in arms.items():
    Xa = np.column_stack([X] + [F[k][:, None] for k in sorted(F)]) if F else X
    z = np.empty(len(y))
    for f in (0, 1):
        tr, te = fold != f, fold == f
        m = lgb.train(prm, lgb.Dataset(Xa[tr], y[tr], init_score=z0[tr]), 300)
        z[te] = m.predict(Xa[te], raw_score=True) + z0[te]
    out[a] = z
    s = z.reshape(n, 10); sc = s[hv][Y[hv] == 1][:, None]
    win = (((s[hv] < sc).sum(1) + 0.5 * ((s[hv] == sc).sum(1) - 1)) / 9).mean()
    print(f"  {a:12s} residual global {AUC(y, z):.5f} within {win:.4f} (base {AUC(y, base):.5f})", flush=True)
uu, inv = np.unique(users, return_inverse=True); rng = np.random.default_rng(0)
wts = [np.bincount(rng.integers(0, len(uu), len(uu)), minlength=len(uu))[inv] for _ in range(100)]
for a in list(arms)[1:]:
    d = [AUC(y, out[a], sample_weight=w) - AUC(y, out["none"], sample_weight=w) for w in wts]
    print(f"{a:12s} vs none: {np.mean(d):+.5f} [{np.percentile(d, 2.5):+.5f}, {np.percentile(d, 97.5):+.5f}]")
np.savez("data/r5b_expo_feats_va.npz", **A, **B)
