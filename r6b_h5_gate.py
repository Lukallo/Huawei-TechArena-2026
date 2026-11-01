#!/usr/bin/env python3
"""H5 gate: per-item log utility scales from r6b_h5_iscale.py (VAL_DAY=4 K14, fitted on pre-cutoff data only;
data/h5/h5_ls_k14_d4_i{LAM}_h-1.npy) as residual columns. Two frames, both on a probit(rank) base (round-12 fix):
  LIGHT : 4-fold-by-user logistic residual over probit(rank(r6_kw team blend)), r12_trend3 row frame (479,090 rows).
  GBDT  : r6b_gate LightGBM residual over the tsfx24g bag (init = probit(rank(bag))), vs its q11 arm.
Columns: ls (raw), ls_c (centred in slate), sphx = sph_roc * exp(ls) and its in-slate rank (rescored taste).
Null arm: the same scales permuted across items.  MODE=light|gbdt|both  LAM=30
"""
import os

import numpy as np
from scipy.stats import norm, rankdata
from sklearn.metrics import roc_auc_score as AUC

F32 = np.float32
LAM = os.environ.get("LAM", "30")
MODE = os.environ.get("MODE", "both")
ls = np.load(f"data/h5/h5_ls_k14_d4_i{float(LAM)}_h-1.npy").astype(np.float64)
lsn = np.random.default_rng(7).permutation(ls)
T = np.load("data/train.npz"); r_item = T["r_item"]; r_user = T["r_user"]; r_click = T["r_click"]
print(f"H5 gate, lambda {LAM}: ls sd {ls.std():.4f}, |ls|>0.05 share {np.mean(np.abs(ls) > 0.05):.3f}", flush=True)
cen = lambda x: (x.reshape(-1, 10) - x.reshape(-1, 10).mean(1, keepdims=True)).ravel()
rk10 = lambda x: np.argsort(np.argsort(x.reshape(-1, 10), 1), 1).ravel().astype(np.float64)


def cols_for(R, sph=None, s=ls):
    v = s[r_item[R].astype(np.int64)]
    out = {"ls": v, "ls_c": cen(v)}
    if sph is not None:
        sx = sph * np.exp(v); out["sphx"] = sx; out["sphx_rk"] = rk10(sx); out["sphx_d"] = cen(sx - sph)
    return out


if MODE in ("light", "both"):
    mR = np.load("data/ovn_Rva.npy"); sR = np.load("data/luka_v94/data/s4_Rva.npy"); keep = np.isin(mR, sR)
    Rv = mR[keep]; y = np.load("data/ovn_yva.npy")[keep].astype(np.float64); n = len(y); E = n // 10
    assert (r_click[Rv] == y).all()
    pv = np.load("data/r6_kw_va.npy")
    z0 = norm.ppf((rankdata(pv) - 0.5) / n)
    u = r_user[Rv].astype(np.int64); fold = (u * 2654435761 % 1000003) % 4
    g0 = AUC(y, z0)
    rng = np.random.default_rng(1); BS = [rng.integers(0, E, E) for _ in range(100)]

    def logit_fit(D, yy, iters=30):
        th = np.zeros(D.shape[1])
        for _ in range(iters):
            p = 1 / (1 + np.exp(-(D @ th))); g = D.T @ (yy - p); H = (D * (p * (1 - p))[:, None]).T @ D
            st = np.linalg.solve(H + 1e-6 * np.eye(len(th)), g); th += st
            if np.abs(st).max() < 1e-9:
                break
        return th

    def resid(xs):
        D = np.column_stack([np.ones(n), z0] + xs); zz = np.empty(n)
        for f in range(4):
            th = logit_fit(D[fold != f], y[fold != f]); zz[fold == f] = D[fold == f] @ th
        dq = [AUC(y[fold == f], zz[fold == f]) - AUC(y[fold == f], z0[fold == f]) for f in range(4)]
        d = []
        for ie in BS:
            ir = (ie[:, None] * 10 + np.arange(10)).ravel(); d.append(AUC(y[ir], zz[ir]) - AUC(y[ir], z0[ir]))
        return AUC(y, zz) - g0, np.quantile(d, [0.025, 0.975]), dq

    print(f"[light] rows {n:,}; r6_kw probit-rank base global {g0:.5f}", flush=True)
    for nm, s in (("null", lsn), ("h5", ls)):
        c = cols_for(Rv, s=s)
        zc = cen(z0); ix = zc * c["ls"]; ix2 = zc * np.expm1(c["ls"])
        for arm, xs in (("ls_c", [c["ls_c"]]), ("ls_c+ls", [c["ls_c"], c["ls"]]), ("ls*zc", [ix, c["ls"]]),
                        ("ls*zc+zc", [ix2, zc, c["ls_c"]])):
            d, ci, dq = resid(xs)
            print(f"  {nm:4s} {arm:8s}: {d:+.5f} [{ci[0]:+.5f}, {ci[1]:+.5f}] folds {[f'{x:+.5f}' for x in dq]}", flush=True)

if MODE in ("gbdt", "both"):
    from r6b_gate import gate, load_base
    B = load_base()
    p = np.load(os.environ.get("BAG", "data/pt2tsx24g_pva_bag.npy")).astype(np.float64)
    B["z0"] = norm.ppf((rankdata(p) - 0.5) / len(p))
    sph = B["X"][:, B["cols"].index("sph_roc")].astype(np.float64)
    arms = {"h5null": cols_for(B["R"], sph, lsn), "h5ls": {k: v for k, v in cols_for(B["R"], s=ls).items()},
            "h5all": cols_for(B["R"], sph, ls)}
    gate(arms, f"h5i{LAM}", B=B)
print("H5 GATE done", flush=True)
