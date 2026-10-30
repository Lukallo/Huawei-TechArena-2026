#!/usr/bin/env python3
"""Q5 scoring on VAL_DAY=4: blend the repeat-row specialist (data/r5l_q5_va.npz) into the base on repeat rows only,
logit p' = logit p + a*(logit p_spec - logit p) + d, with (a, d) chosen on one user fold and applied to the other.
Bases: tsf20 LightGBM (pt2tsf20_pva_lgb, all 479,280 rows) and the team blend (data/aa/team_va.npy, team_greedy's
kept rows; rank blend mapped onto the tsf20 probability distribution by quantile). 150-draw paired user bootstrap.
Also a residual arm: val-only LightGBM on repeat rows, init_score = logit(tsf20), 2-fold by user.

  python r5l_q5_eval.py
"""
import os

import lightgbm as lgb
import numpy as np
from scipy.stats import rankdata
from sklearn.metrics import roc_auc_score as AUC

F32 = np.float32
lg = lambda p: np.log(np.clip(p, 1e-6, 1 - 1e-6) / (1 - np.clip(p, 1e-6, 1 - 1e-6)))
Z = np.load("data/r5l_q5_va.npz")
idx = Z["idx"]
R = np.load("data/pt2tsf20_Rva.npy"); y = np.load("data/pt2tsf20_yva.npy").astype(np.float64)
T = np.load("data/train.npz"); users = T["r_user"][R].astype(np.int64); del T
fold = (users * 2654435761 % 1000003) % 2
base = lg(np.load("data/pt2tsf20_pva_lgb.npy").astype(np.float64))
rep = np.zeros(len(y), bool); rep[idx] = True
print(f"val rows {len(y):,}, repeat {rep.sum():,}; tsf20 global {AUC(y, base):.5f}, within-repeat {AUC(y[rep], base[rep]):.5f}")

# residual arm (val-only, cross-fitted by user)
cols = open("data/pt2tsf20_cols.txt").read().split()
Xr = np.asarray(np.load("data/pt2tsx24_Xva.npy", mmap_mode="r")[idx], dtype=F32)
Xr = np.hstack([Xr, Z["E_va"], Z["full"][:, None].astype(F32)])
prm = dict(objective="binary", learning_rate=0.02, num_leaves=15, min_data_in_leaf=200, feature_fraction=0.6,
           bagging_fraction=0.8, bagging_freq=1, lambda_l2=10, verbose=-1, num_threads=6, seed=0)
res = np.empty(len(idx)); fr = fold[idx]
for f in (0, 1):
    tr, te = fr != f, fr == f
    m = lgb.train(prm, lgb.Dataset(Xr[tr], y[idx][tr], init_score=base[idx][tr]), 250)
    res[te] = m.predict(Xr[te], raw_score=True) + base[idx][te]
del Xr
specs = {"full": Z["full"], "base141": Z["base141"], "resid": res}
for k, s in specs.items():
    print(f"  spec {k:8s} within-repeat {AUC(y[rep], s):.5f}")

A_GRID = np.round(np.arange(0, 1.0001, 0.05), 2); D_GRID = np.round(np.arange(-0.6, 0.6001, 0.1), 2)


def blend(b, s, a, d, ix):
    z = b.copy(); z[ix] = b[ix] + a * (s - b[ix]) + d
    return z


def crossfit(b, s, yy, fo, label, ix):
    """Choose (a, d) on fold f, apply on fold 1-f. Returns the cross-fitted blended logits."""
    out = b.copy(); ch = []
    for f in (0, 1):
        on = fo == f; best = (-1, 0, 0)
        for a in A_GRID:
            for d in D_GRID:
                v = AUC(yy[on], blend(b, s, a, d, ix)[on])
                if v > best[0]:
                    best = (v, a, d)
        ch.append(best[1:])
        z = blend(b, s, *best[1:], ix); out[fo != f] = z[fo != f]
    print(f"    {label}: chosen (a, d) per fold {ch}")
    return out


def boot(yy, z1, z0, uu, n=150):
    _, inv = np.unique(uu, return_inverse=True); nu = inv.max() + 1; rng = np.random.default_rng(0); d = []
    for _ in range(n):
        w = np.bincount(rng.integers(0, nu, nu), minlength=nu)[inv]
        d.append(AUC(yy, z1, sample_weight=w) - AUC(yy, z0, sample_weight=w))
    d = np.array(d)
    return d.mean(), np.percentile(d, 2.5), np.percentile(d, 97.5)


lines = []
keep = np.load("data/aa/team_va_keep.npy"); team = np.load("data/aa/team_va.npy")
kpos = np.full(len(y), -1); kpos[np.nonzero(keep)[0]] = np.arange(keep.sum())
bk = base[keep]; team_cal = np.sort(bk)[rankdata(team, "ordinal").astype(int) - 1]
for k, s in specs.items():
    zb = crossfit(base, s, y, fold, f"tsf20+{k}", idx)
    g0, g1 = AUC(y, base), AUC(y, zb); bm, lo, hi = boot(y, zb, base, users)
    l1 = f"Q5 {k:8s} on tsf20: global {g1:.5f} vs {g0:.5f} ({g1 - g0:+.5f}) boot {bm:+.5f} [{lo:+.5f}, {hi:+.5f}]; within-repeat {AUC(y[rep], zb[rep]):.5f}"
    print(l1, flush=True); lines.append(l1)
    # team: restrict to kept rows, rebase the specialist onto kept-row positions
    sk_idx = kpos[idx]; ok = sk_idx >= 0
    zt = crossfit(team_cal, s[ok], y[keep], fold[keep], f"team+{k}", sk_idx[ok])
    t0, t1 = AUC(y[keep], team_cal), AUC(y[keep], zt); bm, lo, hi = boot(y[keep], zt, team_cal, users[keep])
    l2 = f"Q5 {k:8s} on team : global {t1:.5f} vs {t0:.5f} ({t1 - t0:+.5f}) boot {bm:+.5f} [{lo:+.5f}, {hi:+.5f}]"
    print(l2, flush=True); lines.append(l2)
os.makedirs("logs_r5l", exist_ok=True)
open("logs_r5l/q5_eval.txt", "w").write("\n".join(lines) + "\n")
