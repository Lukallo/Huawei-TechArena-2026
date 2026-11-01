#!/usr/bin/env python3
"""Q19 swap gate: the residual frame over tsf20 is biased toward 0 (the base already holds the popularity-arm ft
columns). Here the cache's ft/sph/svd_roc taste columns are DROPPED and each arm's K14 columns put in their place;
a LightGBM is fitted from scratch on the VAL_DAY=4 rows (2-fold by user, init = logit(postU_pclick) like the
production backbone), so pop and group-mix columns compete on equal terms. Paired user bootstrap.
  ARMS=pop,x0,x4 SEEDS=0,1 python r5l_q19_swap.py
"""
import os
import time

import lightgbm as lgb
import numpy as np
from sklearn.metrics import roc_auc_score as AUC

from r5l_q8_feats import decay_feats

DAY, T0 = 86400, 1737331200; c = T0 + 4 * DAY; F32 = np.float32
t0 = time.time(); say = lambda *x: print(f"[{time.time() - t0:5.0f}s]", *x, flush=True)
ARMS = os.environ.get("ARMS", "pop,x0,x4").split(","); SEEDS = [int(s) for s in os.environ.get("SEEDS", "0,1").split(",")]

T = dict(np.load("data/train.npz")); E = dict(np.load("data/eval.npz"))
R = np.load("data/pt2tsf20_Rva.npy"); y = np.load("data/pt2tsf20_yva.npy").astype(np.float64)
u = T["r_user"][R].astype(np.int64); it = T["r_item"][R].astype(np.int64); t = T["e_ts"][T["r_ev"][R]]
vecs = {}
for arm in ARMS:
    for s in SEEDS:
        sfx = f"_seed{s}" if s else ""
        z = np.load(f"data/ft_c{c}_k14_r0.4_c0.35_e8_w0.5s1t0{'' if arm == 'pop' else arm}{sfx}.npz")
        vecs[f"ft_{arm}_{s}"] = (z["V"].astype(F32), z["b"].astype(F32))
        vecs[f"sph_{arm}_{s}"] = ((np.load(f"data/sphfit_c{c}_k14_q19{arm}_s{s}.npy") * 3.0).astype(F32), None)
F = decay_feats(T, E, c, u, it, t, vecs, taus=(np.inf,)); del T, E
X = np.load("data/pt2tsf20_Xva.npy", mmap_mode="r"); cols = open("data/pt2tsf20_cols.txt").read().split()
drop = [j for j, nm in enumerate(cols) if nm.startswith(("ft_", "sph", "svd_roc"))]
keep = [j for j in range(len(cols)) if j not in drop]
say(f"dropped {len(drop)} taste columns: {[cols[j] for j in drop]}")
logit = lambda p: np.log(np.clip(p, 1e-7, 1 - 1e-7) / (1 - np.clip(p, 1e-7, 1 - 1e-7)))
z0 = logit(np.asarray(X[:, cols.index("postU_pclick")], np.float64))
Xb = np.asarray(X[:, keep], dtype=F32)
fold = (u * 2654435761 % 1000003) % 2
prm = dict(objective="binary", learning_rate=0.03, num_leaves=31, min_data_in_leaf=500, feature_fraction=0.5,
           bagging_fraction=0.8, bagging_freq=1, lambda_l2=10, verbose=-1, num_threads=int(os.environ.get("N_THREADS", 4)))
uu, inv = np.unique(u, return_inverse=True); rng = np.random.default_rng(0)
Wu = [np.bincount(rng.integers(0, len(uu), len(uu)), minlength=len(uu)).astype(np.int32) for _ in range(150)]
res = {}
print(f"swap: X ({len(keep)} cols, taste dropped) + arm K14 taste cols; from scratch, init logit(postU), 2-fold by user")
for s in SEEDS:
    for arm in ARMS:
        ks = [k for k in F if k.startswith((f"dc_ft_{arm}_{s}_", f"dc_sph_{arm}_{s}_"))]
        Xa = np.column_stack([Xb] + [F[k][:, None] for k in ks]); zz = np.empty(len(y))
        for f in (0, 1):
            tr, te = fold != f, fold == f
            mdl = lgb.train(prm, lgb.Dataset(Xa[tr], y[tr], init_score=z0[tr]), 600)
            zz[te] = mdl.predict(Xa[te], raw_score=True) + z0[te]
        del Xa
        res[(arm, s)] = zz
        txt = f"  seed {s} {arm:4s} global {AUC(y, zz):.5f}"
        if arm != "pop":
            d = [AUC(y, zz, sample_weight=w[inv]) - AUC(y, res[('pop', s)], sample_weight=w[inv]) for w in Wu]
            txt += f" | vs pop {AUC(y, zz) - AUC(y, res[('pop', s)]):+.5f} [{np.percentile(d, 2.5):+.5f}, {np.percentile(d, 97.5):+.5f}]"
        print(txt, flush=True)
for arm in ARMS[1:]:
    za = np.mean([res[(arm, s)] for s in SEEDS], 0); zp = np.mean([res[("pop", s)] for s in SEEDS], 0)
    d = [AUC(y, za, sample_weight=w[inv]) - AUC(y, zp, sample_weight=w[inv]) for w in Wu]
    print(f"  seed-avg {arm:4s} vs pop: {AUC(y, za) - AUC(y, zp):+.5f} [{np.percentile(d, 2.5):+.5f}, {np.percentile(d, 97.5):+.5f}]", flush=True)
say("done")
