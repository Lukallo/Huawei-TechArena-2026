#!/usr/bin/env python3
"""Q19 gate, scoring: popularity (production) vs group-mix warm-up companions at the VAL_DAY=4 cutoff, K_SVD=14.

Vectors per arm and seed (from r5l_q19_ft.py / r5l_q19_sphfit.py, logs_r5l/q19_gate_driver.sh):
  ft:  data/ft_c{c}_k14_r0.4_c0.35_e8_w0.5s1t0{x<kappa>}{_seed1}.npz
  sph: data/sphfit_c{c}_k14_q19{pop|x<kappa>}_s{seed}.npy
Features are the pipeline's (ft_full, ft_roc, sph_full, sph_roc, + event dmax), rebuilt with r5l_q8_feats.decay_feats
at tau = inf (checked against the cache in Q8: corr 1.0000), on the pt2tsf20_Rva rows.
  1 exposure leak into ft: R^2 of each ft PC from the day-4 impression basis (items with >= 20 impressions)
  2 standalone within-event AUC (clicked events) + global AUC, paired user bootstrap vs pop (same seed)
  3 residual LightGBM on logit(pt2tsf20_pva_lgb) with the arm's columns, 2-fold by user, paired user bootstrap
  python r5l_q19_eval.py
"""
import os
import time

import lightgbm as lgb
import numpy as np
from sklearn.metrics import roc_auc_score as AUC

from r5l_q8_feats import decay_feats, within_auc
from r5l_q19_sampler import expo_setup

DAY, T0 = 86400, 1737331200; c = T0 + 4 * DAY; F32 = np.float32
t0 = time.time(); say = lambda *x: print(f"[{time.time() - t0:5.0f}s]", *x, flush=True)
ARMS = os.environ.get("ARMS", "pop,x0,x2,x4").split(","); SEEDS = [int(s) for s in os.environ.get("SEEDS", "0,1").split(",")]
NB = int(os.environ.get("NB", 200))


def vec_files(arm, s):
    sfx = f"_seed{s}" if s else ""
    ft = f"data/ft_c{c}_k14_r0.4_c0.35_e8_w0.5s1t0{'' if arm == 'pop' else arm}{sfx}.npz"
    return ft, f"data/sphfit_c{c}_k14_q19{arm}_s{s}.npy"


T = dict(np.load("data/train.npz")); E = dict(np.load("data/eval.npz"))
R = np.load("data/pt2tsf20_Rva.npy"); y = np.load("data/pt2tsf20_yva.npy").astype(np.float64)
u = T["r_user"][R].astype(np.int64); it = T["r_item"][R].astype(np.int64); t = T["e_ts"][T["r_ev"][R]]
vecs = {}
for arm in ARMS:
    for s in SEEDS:
        ff, fs = vec_files(arm, s)
        z = np.load(ff); vecs[f"ft_{arm}_{s}"] = (z["V"].astype(F32), z["b"].astype(F32))
        vecs[f"sph_{arm}_{s}"] = ((np.load(fs) * 3.0).astype(F32), None)

# ---- 1 exposure content of the ft vectors
S = expo_setup(T, E, c); G = S["G"].astype(np.float64); ni = np.bincount(S["Ii"], minlength=G.shape[0]); okI = ni >= 20
Gx = np.c_[np.ones(okI.sum()), G[okI]]
print("\n[1] R^2 of each ft PC (by variance) from the 23-d impression basis, items with >= 20 pre-cutoff impressions")
for nm, (V, b) in vecs.items():
    if not nm.startswith("ft_"):
        continue
    Vc = V - V.mean(0); W = np.linalg.svd(Vc[okI], full_matrices=False)[2]; P_ = (Vc[okI] @ W.T).astype(np.float64)
    beta = np.linalg.lstsq(Gx, P_, rcond=None)[0]; r2 = 1 - ((P_ - Gx @ beta) ** 2).sum(0) / ((P_ - P_.mean(0)) ** 2).sum(0)
    rb = 1 - ((b[okI, 0] - Gx @ np.linalg.lstsq(Gx, b[okI, 0], rcond=None)[0]) ** 2).sum() / ((b[okI, 0] - b[okI, 0].mean()) ** 2).sum()
    print(f"  {nm:10s} PCs 0-13: " + " ".join(f"{x:.2f}" for x in r2) + f" | mean 0-7 {r2[:8].mean():.3f}, 8-13 {r2[8:].mean():.3f} | bias {rb:.3f}")
del S, G, Gx

F = decay_feats(T, E, c, u, it, t, vecs, taus=(np.inf,))
say(f"features: {len(F)} columns")
X = np.load("data/pt2tsf20_Xva.npy", mmap_mode="r"); cols = open("data/pt2tsf20_cols.txt").read().split()
print(f"check vs cache (K20 cache, K14 here, so only roughly): corr(ft_pop_0 roc, cache ft_roc) "
      f"{np.corrcoef(F['dc_ft_pop_0_roc_inf'], np.asarray(X[:, cols.index('ft_roc')]))[0, 1]:.3f}")

# ---- 2 standalone, paired user bootstrap (one event per user)
Y = y.reshape(-1, 10); okE = Y.max(1) == 1; nE = len(Y)
rng = np.random.default_rng(0); uu, inv = np.unique(u, return_inverse=True)
Wu = [np.bincount(rng.integers(0, len(uu), len(uu)), minlength=len(uu)).astype(np.int32) for _ in range(NB)]
Wev = [w[inv[::10]] for w in Wu]                     # per-event weights (rows come in blocks of 10 per event)


class _W:  # row weights built on demand (keeps 200 x 479k arrays out of memory)
    def __getitem__(self, k):
        return [w[inv] for w in Wu[k]] if isinstance(k, slice) else Wu[k][inv]


W = _W()


def ev_auc(s):
    Sx = s.reshape(-1, 10)[okE]; Yx = Y[okE]
    sp_ = (Sx * Yx).sum(1) / Yx.sum(1)
    gt = (Sx < sp_[:, None]) & (Yx == 0); eq = (Sx == sp_[:, None]) & (Yx == 0)
    return (gt.sum(1) + 0.5 * eq.sum(1)) / (Yx == 0).sum(1)


print("\n[2] standalone: within-event AUC (clicked events) | global AUC; diff vs pop, same seed [95% user bootstrap]")
for feat in ("ft", "sph"):
    for kind in ("roc", "full"):
        base = {s: F[f"dc_{feat}_pop_{s}_{kind}_inf"] for s in SEEDS}
        for arm in ARMS:
            line = []
            for s in SEEDS:
                x = F[f"dc_{feat}_{arm}_{s}_{kind}_inf"]; a = ev_auc(x)
                txt = f"s{s} within {a.mean():.5f} global {AUC(y, x):.5f}"
                if arm != "pop":
                    d = a - ev_auc(base[s]); bd = [np.average(d, weights=w[okE]) for w in Wev]
                    gd = [AUC(y, x, sample_weight=w) - AUC(y, base[s], sample_weight=w) for w in W[:60]]
                    txt += (f" | dW {d.mean():+.5f} [{np.percentile(bd, 2.5):+.5f}, {np.percentile(bd, 97.5):+.5f}]"
                            f" dG {AUC(y, x) - AUC(y, base[s]):+.5f} [{np.percentile(gd, 2.5):+.5f}, {np.percentile(gd, 97.5):+.5f}]")
                line.append(txt)
            print(f"  {feat}_{kind:4s} {arm:4s} " + " || ".join(line), flush=True)

if os.environ.get("NO_RESID"):
    raise SystemExit
# ---- 3 residual LightGBM over logit(tsf20 LGB)
base = np.load("data/pt2tsf20_pva_lgb.npy")
logit = lambda p: np.log(np.clip(p, 1e-7, 1 - 1e-7) / (1 - np.clip(p, 1e-7, 1 - 1e-7)))
z0 = logit(base); fold = (u * 2654435761 % 1000003) % 2
prm = dict(objective="binary", learning_rate=0.02, num_leaves=31, min_data_in_leaf=500, feature_fraction=0.5,
           bagging_fraction=0.8, bagging_freq=1, lambda_l2=10, verbose=-1, num_threads=int(os.environ.get("N_THREADS", 4)))
Xb = np.asarray(X, dtype=F32)
res = {}
print(f"\n[3] residual LightGBM on logit(tsf20) (base {AUC(y, base):.5f}), X + the arm's 8 K14 taste columns, 2-fold by user", flush=True)
for s in SEEDS:
    for arm in ARMS:
        ks = [k for k in F if k.startswith((f"dc_ft_{arm}_{s}_", f"dc_sph_{arm}_{s}_"))]
        Xa = np.column_stack([Xb] + [F[k][:, None] for k in ks]); zz = np.empty(len(y))
        for f in (0, 1):
            tr, te = fold != f, fold == f
            mdl = lgb.train(prm, lgb.Dataset(Xa[tr], y[tr], init_score=z0[tr]), 300)
            zz[te] = mdl.predict(Xa[te], raw_score=True) + z0[te]
        del Xa
        res[(arm, s)] = zz
        txt = f"  seed {s} {arm:4s} ({len(ks)} cols) residual global {AUC(y, zz):.5f}"
        if arm != "pop":
            d = [AUC(y, zz, sample_weight=w) - AUC(y, res[('pop', s)], sample_weight=w) for w in W[:150]]
            txt += f" | vs pop {AUC(y, zz) - AUC(y, res[('pop', s)]):+.5f} [{np.percentile(d, 2.5):+.5f}, {np.percentile(d, 97.5):+.5f}]"
        print(txt, flush=True)
for arm in ARMS[1:]:
    za = np.mean([res[(arm, s)] for s in SEEDS], 0); zp = np.mean([res[("pop", s)] for s in SEEDS], 0)
    d = [AUC(y, za, sample_weight=w) - AUC(y, zp, sample_weight=w) for w in W[:150]]
    print(f"  seed-avg {arm:4s} vs pop: {AUC(y, za) - AUC(y, zp):+.5f} [{np.percentile(d, 2.5):+.5f}, {np.percentile(d, 97.5):+.5f}]", flush=True)
say("done")
