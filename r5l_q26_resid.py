#!/usr/bin/env python3
"""Q26 gate: heavy-user features as a residual on the Q11 exposure bag (pt2tsx24e_pva_bag), VAL_DAY=4.

Frame (as r5l_q8_feats.py): LightGBM on ALL val rows, init_score = logit(bag), inputs = the tsf20 cache columns + one
feature family (NaN outside the heavy segment: h_len 20, >= 50 pre-cutoff impressions), 2-fold by user, 2 seeds
averaged. (A heavy-rows-only residual is invalid here: the bag is a rank average, so refitting only the heavy rows'
scale breaks the global ranking; global fell to 0.704.) Every arm is compared with the 'none' arm (same residual, cache columns only), paired user bootstrap.
  python r5l_q26_resid.py            # all arms
  ARMS=mnl,beta python r5l_q26_resid.py
"""
import os
import sys

import numpy as np
from sklearn.metrics import roc_auc_score as AUC

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "docs", "R5_LOOP", "diag"))
from r6_common import mem  # noqa: E402

F32 = np.float32


def within_auc(y, s):
    Y = y.reshape(-1, 10); S = s.reshape(-1, 10); ok = (Y.max(1) == 1) & (Y.min(1) == 0)
    Y, S = Y[ok], S[ok]
    sp_ = (S * Y).sum(1) / np.maximum(Y.sum(1), 1)
    gt = (S < sp_[:, None]) & (Y == 0); eq = (S == sp_[:, None]) & (Y == 0)
    return float(((gt.sum(1) + 0.5 * eq.sum(1)) / np.maximum((Y == 0).sum(1), 1)).mean())


if __name__ == "__main__":
    import lightgbm as lgb
    T = np.load("data/train.npz")
    R = np.load("data/pt2tsf20_Rva.npy"); y = np.load("data/pt2tsf20_yva.npy").astype(np.float64)
    assert (np.load("data/pt2tsx24e_Rva.npy") == R).all()
    u = T["r_user"][R].astype(np.int64)
    Q = dict(np.load("data/r5l_q26_va.npz")); heavy = Q.pop("heavy")
    bag = np.load("data/pt2tsx24e_pva_bag.npy")
    logit = lambda p: np.log(np.clip(p, 1e-6, 1 - 1e-6) / (1 - np.clip(p, 1e-6, 1 - 1e-6)))
    z0 = logit(bag)
    X = np.load("data/pt2tsf20_Xva.npy", mmap_mode="r"); cols = open("data/pt2tsf20_cols.txt").read().split()
    hr = np.flatnonzero(heavy)
    Xh = np.asarray(X[hr], dtype=F32); yh = y[hr]; uh = u[hr]; zh = z0[hr]
    print(f"heavy rows {len(hr)}; bag global {AUC(y, z0):.5f}, heavy {AUC(yh, zh):.5f}, "
          f"heavy within {within_auc(yh, zh):.5f}; mem {[round(x, 2) for x in mem()]}", flush=True)

    # standalone within-event AUC on heavy events (diagnostic)
    sph = np.asarray(X[hr, cols.index("sph_roc")])
    print(f"standalone heavy within: cache sph_roc {within_auc(yh, sph):.5f}, ft_roc "
          f"{within_auc(yh, np.asarray(X[hr, cols.index('ft_roc')])):.5f}")
    for k in sorted(Q) if os.environ.get("STANDALONE") else []:
        if k.endswith("_dmax"):
            continue
        v = Q[k][hr]
        if np.isnan(v).any():
            v = np.nan_to_num(v, nan=np.nanmin(v) - 1)
        print(f"  {k:22s} within {within_auc(yh, v):.5f}  rowAUC {AUC(yh, v):.5f}")
    sys.stdout.flush()

    fams = ["disp", "last", "kern", "mix", "skip", "beta", "mnl"]
    arms = {"none": []}
    for f_ in fams:
        arms[f_] = sorted(k for k in Q if k.startswith(f_ + "_"))
    arms["all"] = sorted(k for k in Q if not k.startswith("base_"))
    sel = os.environ.get("ARMS")
    if sel:
        arms = {a: ks for a, ks in arms.items() if a == "none" or a in sel.split(",")}
    fold = (u * 2654435761 % 1000003) % 2
    del Xh
    Xall = np.asarray(X, dtype=F32)
    nthr = int(os.environ.get("N_THREADS", 4))
    seeds = [int(s) for s in os.environ.get("SEEDS", "0,1").split(",")]
    res = {}
    for a, ks in arms.items():
        Xa = np.column_stack([Xall] + [Q[k][:, None] for k in ks]) if ks else Xall
        zz = np.zeros(len(y))
        for sd in seeds:
            prm = dict(objective="binary", learning_rate=0.02, num_leaves=31, min_data_in_leaf=500,
                       feature_fraction=0.5, bagging_fraction=0.8, bagging_freq=1, lambda_l2=10, verbose=-1,
                       num_threads=nthr, seed=sd)
            for f in (0, 1):
                tr, te = fold != f, fold == f
                mdl = lgb.train(prm, lgb.Dataset(Xa[tr], y[tr], init_score=z0[tr]), 300)
                zz[te] += (mdl.predict(Xa[te], raw_score=True) + z0[te]) / len(seeds)
        if ks:
            del Xa
        full = zz
        res[a] = full
        print(f"  {a:6s} ({len(ks):2d} cols) global {AUC(y, full):.5f}  heavy {AUC(yh, zz[hr]):.5f}  heavy within "
              f"{within_auc(yh, zz[hr]):.5f}  mem {[round(x, 2) for x in mem()]}", flush=True)
    uu, inv = np.unique(u, return_inverse=True); rng = np.random.default_rng(0)
    wts = [np.bincount(rng.integers(0, len(uu), len(uu)), minlength=len(uu))[inv] for _ in range(150)]
    d0 = [AUC(y, res["none"], sample_weight=w) - AUC(y, z0, sample_weight=w) for w in wts[:60]]
    print(f"  none vs bag (recalibration only): {np.mean(d0):+.5f} [{np.percentile(d0, 2.5):+.5f}, {np.percentile(d0, 97.5):+.5f}]")
    for a in arms:
        if a == "none":
            continue
        d = np.array([AUC(y, res[a], sample_weight=w) - AUC(y, res["none"], sample_weight=w) for w in wts])
        print(f"  {a:6s} vs none, global: {d.mean():+.5f} [{np.percentile(d, 2.5):+.5f}, {np.percentile(d, 97.5):+.5f}]"
              f"  P(>0) {np.mean(d > 0):.2f}", flush=True)
    np.savez("data/r5l_q26_resid_va.npz", **{a: v.astype(F32) for a, v in res.items()})
