#!/usr/bin/env python3
"""Small-but-positive levers, measured together (29 Oct). Each was measured alone on an older stack and dropped for
being under the bar: co-show slate features (+0.00057 global, slate_gbdt_exp.py), consensus sphere fits +
disagreement (+0.00016, diversity_test.py). Here they go into ONE residual model, so their overlap is counted.

Base: the tsf K24 single LightGBM on VAL_DAY=4 (data/spec/pt2tsn24_*; same rows as ovn_*). Residual LightGBM from
init_score = logit(base) on the 141 pipeline features plus each arm's extra features, 2-fold by user; paired
bootstrap over users against the no-extra arm.

  VAL_DAY=4 K_SVD=14 python small_levers.py
"""
import os

import lightgbm as lgb
import numpy as np
import scipy.sparse as sp
from scipy.sparse.linalg import svds
from sklearn.metrics import roc_auc_score

import pipeline as P

T, E, NU, NI, F32 = P.T, P.E, P.NU, P.NI, np.float32
c = P.T0 + 4 * P.DAY
R = np.load("data/spec/pt2tsn24_Rva.npy"); y = np.load("data/spec/pt2tsn24_yva.npy").astype(np.float64)
X = np.load("data/spec/pt2tsn24_Xva.npy").astype(F32); base = np.load("data/spec/pt2tsn24_pva_lgb.npy")
assert (np.load("data/ovn_Rva.npy") == R).all(), "consensus features are keyed to ovn rows"
logit = lambda p: np.log(np.clip(p, 1e-7, 1 - 1e-7) / (1 - np.clip(p, 1e-7, 1 - 1e-7)))
unit = lambda A: (A / (np.linalg.norm(A, axis=1, keepdims=True) + 1e-9)).astype(F32)


def slate_feats():
    """slate_gbdt_exp.feats for the validation rows at the day-4 cutoff ("_all": train + own + eval slates)."""
    f = "data/small_levers_slate_va.npz"
    if os.path.exists(f):
        return dict(np.load(f))
    Vf = np.load(f"data/ft_c{c}_k14_r0.4_c0.35_e8.npz")["V"]; Vc = Vf - Vf.mean(0)
    Vu = unit(Vc @ np.linalg.svd(Vc, full_matrices=False)[2][:8].T)
    u, it, ev = T["r_user"][R], T["r_item"][R], T["r_ev"][R]
    m = T["r_ts"] < c
    srcs = {"tr": [(T["r_user"][m], T["r_item"][m], T["r_ev"][m])],
            "all": [(T["r_user"][m], T["r_item"][m], T["r_ev"][m]), (u, it, ev),
                    (E["r_user"], E["r_item"], E["r_ev"] + len(T["e_ts"]))]}
    k = np.searchsorted(P.L_ts, c); lu, li = P.L_u[:k], P.L_i[:k]
    F = {}
    for tag, parts in srcs.items():
        su, si, se = (np.concatenate(a) for a in zip(*parts))
        Pl = np.zeros((NU, 8), F32); np.add.at(Pl, su, Vu[si])
        F[f"pool_cos_{tag}"] = np.einsum("ij,ij->i", unit(Pl)[u], Vu[it])
        _, se = np.unique(se, return_inverse=True)
        Ms = sp.csr_matrix((np.ones(len(si), F32), (se, si)), shape=(se.max() + 1, NI)); Ms.data[:] = 1
        C = (Ms.T @ Ms).tocsr(); C.setdiag(0); C.eliminate_zeros()
        dg = np.sqrt(np.maximum(np.asarray(C.sum(1)).ravel(), 1))
        _, s_, Vt = svds((sp.diags(1 / dg) @ C @ sp.diags(1 / dg)).astype(np.float64), k=16, random_state=0)
        G = unit(Vt.T * np.sqrt(s_))
        Q = np.zeros((NU, 16), F32); np.add.at(Q, lu, G[li])
        F[f"cooc_cos_{tag}"] = np.einsum("ij,ij->i", unit(Q)[u], G[it])
    for nm in list(F):
        v = F[nm].reshape(-1, 10); F[nm + "_dmax"] = (v - v.max(1, keepdims=True)).ravel()
    np.savez(f, **F)
    return F


S = slate_feats(); Dv = dict(np.load("data/div_feats.npz"))
cons = {k: v for k, v in Dv.items() if k.startswith("cons_")}
arms = {"none": {}, "slate": S, "cons": cons, "slate+cons": {**S, **cons}}
print("extra features:", {a: len(f) for a, f in arms.items()})

users = T["r_user"][R].astype(np.int64); fold = (users * 2654435761 % 1000003) % 2
prm = dict(objective="binary", learning_rate=0.02, num_leaves=31, min_data_in_leaf=500, feature_fraction=0.5,
           bagging_fraction=0.8, bagging_freq=1, lambda_l2=10, verbose=-1, num_threads=int(os.environ.get("N_THREADS", 6)))
z0 = logit(base); out = {}
for a, F in arms.items():
    Xa = np.column_stack([X] + [F[k].astype(F32)[:, None] for k in sorted(F)]) if F else X
    z = np.empty(len(y))
    for f in (0, 1):
        tr, te = fold != f, fold == f
        m = lgb.train(prm, lgb.Dataset(Xa[tr], y[tr], init_score=z0[tr]), 300)
        z[te] = m.predict(Xa[te], raw_score=True) + z0[te]
    out[a] = z
    print(f"  {a:11s} residual AUC {roc_auc_score(y, z):.5f}  (base {roc_auc_score(y, base):.5f})", flush=True)

uu, inv = np.unique(users, return_inverse=True); rng = np.random.default_rng(0)
draws = [rng.integers(0, len(uu), len(uu)) for _ in range(150)]
wts = [np.bincount(d, minlength=len(uu))[inv] for d in draws]
for a in ("slate", "cons", "slate+cons"):
    d = [roc_auc_score(y, out[a], sample_weight=w) - roc_auc_score(y, out["none"], sample_weight=w) for w in wts]
    print(f"{a:11s} vs none: {np.mean(d):+.5f} [{np.percentile(d, 2.5):+.5f}, {np.percentile(d, 97.5):+.5f}]")
np.savez("data/small_levers_val_z.npz", **out)
