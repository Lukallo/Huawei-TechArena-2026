"""Issue #3, all checks at the GBDT level: add slate features to the cached eval-like feature matrix
(VAL_DAY=4 CACHE_X=1 CACHE_PRE=v4_ ... python pipeline.py val) and retrain LightGBM with vs without them.

Features (each built as of the row's own cutoff, sphere-8 vectors of that cutoff, no labels after it):
  pool_cos   cos(centroid of every item shown to the user, candidate)           check 2
  cooc_cos   cos(user's click taste, candidate) in co-shown item x item SVD-16   check 1
each from train slates before the cutoff only ("_tr"), or + the target events' own slates + the eval slates ("_all", check 3).

  VAL_DAY=4 K_SVD=14 python slate_gbdt_exp.py              (SEEDS=1,2,3 averages 3 LightGBM seeds per arm)
"""
import os

import lightgbm as lgb
import numpy as np
import scipy.sparse as sp
from scipy.sparse.linalg import svds

import slate_common as S

P, T, E, F32, NU, NI, D = S.P, S.T, S.E, S.F32, S.NU, S.NI, S.D
cols = open(f"{P.DATA}/v4_cols.txt").read().split("\n")
Xtr, ytr, Rtr = np.load(f"{P.DATA}/v4_Xtr.npy"), np.load(f"{P.DATA}/v4_ytr.npy"), np.load(f"{P.DATA}/v4_Rtr.npy")
Xva, yva, Rva = np.load(f"{P.DATA}/v4_Xva.npy"), np.load(f"{P.DATA}/v4_yva.npy"), np.load(f"{P.DATA}/v4_Rva.npy")
assert (yva == S.y).all() and (T["r_item"][Rva] == S.it).all()
end = S.c
cuts = [P.T0 + d * P.DAY for d in range(1, int((end - P.T0) / P.DAY))]
sizes = [10 * len(P.first_events(c_, end)) for c_ in cuts]
assert sum(sizes) == len(Rtr)


def sphere(c):
    Vf = np.load(f"{P.DATA}/ft_c{int(c)}_k{P.K_SVD}_r{P.SVD_ROW}_c{P.SVD_COL}_e{P.FT_EPOCHS}.npz")["V"]
    Vc = Vf - Vf.mean(0); Vs = Vc @ np.linalg.svd(Vc, full_matrices=False)[2][:D].T
    return (Vs / (np.linalg.norm(Vs, axis=1, keepdims=True) + 1e-9)).astype(F32)


def unit(A):
    return (A / (np.linalg.norm(A, axis=1, keepdims=True) + 1e-9)).astype(F32)


def feats(c, rows):
    Vu = sphere(c)
    u, it, ev = T["r_user"][rows], T["r_item"][rows], T["r_ev"][rows]
    m = T["r_ts"] < c
    srcs = {"tr": [(T["r_user"][m], T["r_item"][m], T["r_ev"][m])],
            "all": [(T["r_user"][m], T["r_item"][m], T["r_ev"][m]), (u, it, ev),   # own slates: ev ids are train events >= c
                    (E["r_user"], E["r_item"], E["r_ev"] + len(T["e_ts"]))]}
    k = np.searchsorted(P.L_ts, c); lu, li = P.L_u[:k], P.L_i[:k]
    F = {}
    for tag, parts in srcs.items():
        su, si, se = (np.concatenate(a) for a in zip(*parts))
        Pl = np.zeros((NU, D), F32); np.add.at(Pl, su, Vu[si])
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
    P.log(f"  slate feats c=day{(c - P.T0) / P.DAY:g}: {len(rows):,} rows")
    return F


# keyed by everything the features depend on, so a changed K_SVD / fine-tune / cutoff never reuses stale features
cache = f"{P.DATA}/v4_slate_feats_c{int(S.c)}_k{P.K_SVD}_r{P.SVD_ROW}_c{P.SVD_COL}_e{P.FT_EPOCHS}.npz"
if os.path.exists(cache):
    z = np.load(cache); Ftr = {k[3:]: z[k] for k in z if k.startswith("tr_")}; Fva = {k[3:]: z[k] for k in z if k.startswith("va_")}
else:
    parts, o = [], 0
    for c_, n_ in zip(cuts, sizes):
        parts.append(feats(c_, Rtr[o:o + n_])); o += n_
    Ftr = {k: np.concatenate([p[k] for p in parts]) for k in parts[0]}
    Fva = feats(end, Rva)
    np.savez(cache, **{f"tr_{k}": v for k, v in Ftr.items()}, **{f"va_{k}": v for k, v in Fva.items()})
SEEDS = [int(s) for s in os.environ.get("SEEDS", "1").split(",")]
prm = dict(objective="binary", learning_rate=0.03, num_leaves=31, min_data_in_leaf=1000, feature_fraction=0.4,
           bagging_fraction=0.8, bagging_freq=1, lambda_l2=10, verbose=-1, num_threads=12, seed=1, feature_pre_filter=False)


def fit(extra):
    """Mean prediction over SEEDS (training noise: feature/bagging subsampling changes when columns are added)."""
    A = np.hstack([Xtr] + [Ftr[k][:, None] for k in extra]) if extra else Xtr
    B = np.hstack([Xva] + [Fva[k][:, None] for k in extra]) if extra else Xva
    ps = [lgb.train(dict(prm, seed=sd), lgb.Dataset(A, ytr), 1000).predict(B) for sd in SEEDS]
    if len(SEEDS) > 1:
        P.log(f"  {extra[:1]} per-seed global AUC: " + " ".join(f"{S.roc_auc_score(yva, p):.5f}" for p in ps))
    return np.mean(ps, 0)


p0 = fit([])
print(f"baseline LightGBM (v4 cache, {len(cols)} feats, fixed 1000 rounds, seeds {SEEDS}): within {S.within_ev(p0).mean():.4f}  "
      f"global {S.roc_auc_score(yva, p0):.5f}", flush=True)
for tag, extra in (("+ pool_cos (train slates)", ["pool_cos_tr", "pool_cos_tr_dmax"]),
                   ("+ pool_cos (+ own + eval slates)", ["pool_cos_all", "pool_cos_all_dmax"]),
                   ("+ cooc_cos (train slates)", ["cooc_cos_tr", "cooc_cos_tr_dmax"]),
                   ("+ cooc_cos (+ own + eval slates)", ["cooc_cos_all", "cooc_cos_all_dmax"]),
                   ("+ all four", ["pool_cos_tr", "pool_cos_all", "cooc_cos_tr", "cooc_cos_all"])):
    print(S.fmt(f"  {tag}", S.compare(p0, fit(extra))), flush=True)
