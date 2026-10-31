#!/usr/bin/env python3
"""Round 6 Track B gate: LightGBM residual over the current exposure bag (pt2tsx24g_pva_bag, the Q28 tsfx24g
production bag), real VAL_DAY=4, all 479,280 val rows. Same frame as r5l_q23_resid.py: init_score = logit(bag);
inputs = tsf20 cache columns + Q11's 38 exposure columns (the 'q11' reference arm) + the arm's columns. 2-fold by
user, 2 seeds, 300 rounds. Reports, vs q11: full-val delta, 150-draw paired user bootstrap CI, and the delta on 4
user-hash quarters (the fold CI).
  from r6b_gate import gate; gate({"arm": {"col": arr, ...}}, tag="q9")
"""
import os
import sys

import numpy as np
from sklearn.metrics import roc_auc_score as AUC

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "docs", "R5_LOOP", "diag"))
from r6_common import mem  # noqa: E402
from r5l_q26_resid import within_auc  # noqa: E402

F32 = np.float32
BAG = os.environ.get("BAG", "data/pt2tsx24g_pva_bag.npy")


def load_base():
    T = np.load("data/train.npz")
    R = np.load("data/pt2tsf20_Rva.npy"); y = np.load("data/pt2tsf20_yva.npy").astype(np.float64)
    assert (np.load("data/pt2tsx24g_Rva.npy") == R).all()
    u = T["r_user"][R].astype(np.int64); del T
    p = np.clip(np.load(BAG).astype(np.float64), 1e-6, 1 - 1e-6); z0 = np.log(p / (1 - p))
    X = np.load("data/pt2tsf20_Xva.npy").astype(F32)
    cols = open("data/pt2tsf20_cols.txt").read().split()
    Q11 = dict(np.load("data/r5l_q23_q11_va.npz"))
    return dict(R=R, y=y, u=u, z0=z0, X=X, cols=cols, Q11=Q11)


def gate(arms, tag, B=None, nthr=None, rounds=300, seeds=(0, 1)):
    import lightgbm as lgb
    B = B or load_base()
    y, u, z0, X, Q11 = B["y"], B["u"], B["z0"], B["X"], B["Q11"]
    nthr = nthr or int(os.environ.get("N_THREADS", 6))
    q11k = sorted(Q11)
    base = np.column_stack([X] + [Q11[k][:, None] for k in q11k]).astype(F32)
    print(f"[{tag}] rows {len(y):,}; bag global {AUC(y, z0):.5f} within {within_auc(y, z0):.5f}; "
          f"mem {[round(x, 2) for x in mem()]}", flush=True)
    fold = (u * 2654435761 % 1000003) % 2
    quart = (u * 40503 % 1000033) % 4
    res = {}
    allarms = {"q11": {}}; allarms.update(arms)
    for a, extra in allarms.items():
        ks = list(extra)
        Xa = np.column_stack([base] + [np.asarray(extra[k], F32)[:, None] for k in ks]) if ks else base
        zz = np.zeros(len(y))
        for sd in seeds:
            prm = dict(objective="binary", learning_rate=0.02, num_leaves=31, min_data_in_leaf=500,
                       feature_fraction=0.5, bagging_fraction=0.8, bagging_freq=1, lambda_l2=10, verbose=-1,
                       num_threads=nthr, seed=sd)
            for f in (0, 1):
                tr, te = fold != f, fold == f
                mdl = lgb.train(prm, lgb.Dataset(Xa[tr], y[tr], init_score=z0[tr], free_raw_data=True), rounds)
                zz[te] += (mdl.predict(Xa[te], raw_score=True) + z0[te]) / len(seeds)
                if ks and sd == 0 and f == 0:
                    imp = mdl.feature_importance("gain"); nb = base.shape[1]
                    top = [j for j in np.argsort(-imp) if j >= nb][:12]
                    print(f"   top new-col gain: {[(ks[j - nb], round(float(imp[j]))) for j in top]}; "
                          f"new share {imp[nb:].sum() / imp.sum():.3f}", flush=True)
        if ks:
            del Xa
        res[a] = zz
        print(f"  {a:14s} ({len(ks):3d} cols) global {AUC(y, zz):.5f}  within {within_auc(y, zz):.5f}  "
              f"mem {[round(x, 2) for x in mem()]}", flush=True)
    uu, inv = np.unique(u, return_inverse=True); rng = np.random.default_rng(0)
    wts = [np.bincount(rng.integers(0, len(uu), len(uu)), minlength=len(uu))[inv] for _ in range(150)]
    ref = np.array([AUC(y, res["q11"], sample_weight=w) for w in wts])
    out = {}
    for a in arms:
        d = np.array([AUC(y, res[a], sample_weight=w) for w in wts]) - ref
        dq = [AUC(y[quart == q], res[a][quart == q]) - AUC(y[quart == q], res["q11"][quart == q]) for q in range(4)]
        full = AUC(y, res[a]) - AUC(y, res["q11"])
        out[a] = (full, np.percentile(d, 2.5), np.percentile(d, 97.5), dq)
        print(f"  {a:14s} vs q11: {full:+.5f}  boot [{np.percentile(d, 2.5):+.5f}, {np.percentile(d, 97.5):+.5f}]"
              f"  P(>0) {np.mean(d > 0):.2f}  quarters {[f'{x:+.5f}' for x in dq]}  "
              f"within {within_auc(y, res[a]) - within_auc(y, res['q11']):+.5f}", flush=True)
    np.savez(f"data/r6b_{tag}_resid_va.npz", **{a: v.astype(F32) for a, v in res.items()})
    return out
