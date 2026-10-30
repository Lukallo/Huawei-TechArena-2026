#!/usr/bin/env python3
"""Q23 + Q16 gate 1: LightGBM residual on the Q11 exposure bag (pt2tsx24e_pva_bag), real VAL_DAY=4, all rows
(the bag is a rank average, so no per-segment refit; see Q26). init_score = logit(bag); inputs = tsf20 cache columns
(+ Q11's 38 exposure columns in every arm except 'none') + the arm's columns. 2-fold by user, 2 seeds, 300 rounds.
Paired user bootstrap (150 draws) vs 'q11' (cache + Q11 columns) and vs 'none' (cache only).
  python r5l_q23_resid.py              ARMS=q23,bil_r8 python r5l_q23_resid.py
"""
import os
import sys

import numpy as np
from sklearn.metrics import roc_auc_score as AUC

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "docs", "R5_LOOP", "diag"))
from r6_common import mem  # noqa: E402
from r5l_q26_resid import within_auc  # noqa: E402

F32 = np.float32

if __name__ == "__main__":
    import lightgbm as lgb
    T = np.load("data/train.npz")
    R = np.load("data/pt2tsf20_Rva.npy"); y = np.load("data/pt2tsf20_yva.npy").astype(np.float64)
    assert (np.load("data/pt2tsx24e_Rva.npy") == R).all()
    u = T["r_user"][R].astype(np.int64)
    bag = np.load("data/pt2tsx24e_pva_bag.npy")
    z0 = np.log(np.clip(bag, 1e-6, 1 - 1e-6) / (1 - np.clip(bag, 1e-6, 1 - 1e-6)))
    Q11 = dict(np.load("data/r5l_q23_q11_va.npz")); G = dict(np.load("data/r5l_q23_va.npz"))
    B = dict(np.load("data/r5l_q23_bil_va.npz"))
    B.update({k.replace("bilA", "bilG"): v for k, v in np.load("data/r5l_q23_bil_va_glob.npz").items()})
    zo = np.load("data/r5b_bilin_val_t24.npz"); pos = np.empty(R.max() + 1, np.int64); pos[zo["rows"].ravel()] = np.arange(zo["rows"].size)
    bv = zo["bil"].ravel()[pos[R]].reshape(-1, 10)
    B["bilold"] = bv.ravel().astype(F32); B["bilold_dmax"] = (bv - bv.max(1, keepdims=True)).ravel().astype(F32)
    B["bilold_rk"] = bv.argsort(1).argsort(1).ravel().astype(F32)
    X = np.load("data/pt2tsf20_Xva.npy").astype(F32)
    print(f"rows {len(y):,}; bag global {AUC(y, z0):.5f}; mem {[round(x, 2) for x in mem()]}", flush=True)
    q11 = sorted(Q11); g_all = sorted(G); g_nocat = [k for k in g_all if k != "g_grp"]
    bil = lambda nm: [nm, nm + "_dmax", nm + "_rk"]
    arms = {"none": ([], []), "q11": (q11, []),
            "q23": (q11 + g_all, ["g_grp"]), "q23_nocat": (q11 + g_nocat, []),
            "q23_core": (q11 + ["g_lpi", "g_lpi_rel", "g_lpi_dmax", "g_exwin", "g_exwin_dmax", "g_nsame", "g_grp"], ["g_grp"]),
            "bilold": (q11 + bil("bilold"), [])}
    for r in (4, 8, 12, "full"):
        arms[f"bil_r{r}"] = (q11 + bil(f"bilA_r{r}"), [])
    for r in (12, "full"):
        arms[f"bilG_r{r}"] = (q11 + bil(f"bilG_r{r}"), [])
    arms["all"] = (q11 + g_all + bil("bilA_r8") + bil("bilG_r12") + bil("bilold"), ["g_grp"])
    sel = os.environ.get("ARMS")
    if sel:
        arms = {a: v for a, v in arms.items() if a in ("none", "q11") or a in sel.split(",")}
    src = {**Q11, **G, **B}
    fold = (u * 2654435761 % 1000003) % 2
    nthr = int(os.environ.get("N_THREADS", 4)); seeds = [0, 1]
    res = {}
    for a, (ks, cats) in arms.items():
        Xa = np.column_stack([X] + [src[k][:, None] for k in ks]) if ks else X
        cat_idx = [X.shape[1] + ks.index(c) for c in cats]
        zz = np.zeros(len(y))
        for sd in seeds:
            prm = dict(objective="binary", learning_rate=0.02, num_leaves=31, min_data_in_leaf=500,
                       feature_fraction=0.5, bagging_fraction=0.8, bagging_freq=1, lambda_l2=10, verbose=-1,
                       num_threads=nthr, seed=sd, cat_smooth=50, min_data_per_group=500)
            for f in (0, 1):
                tr, te = fold != f, fold == f
                ds = lgb.Dataset(Xa[tr], y[tr], init_score=z0[tr], categorical_feature=cat_idx or "auto")
                mdl = lgb.train(prm, ds, 300)
                zz[te] += (mdl.predict(Xa[te], raw_score=True) + z0[te]) / len(seeds)
                if a == "all" and sd == 0 and f == 0:
                    imp = mdl.feature_importance("gain"); names = list(range(X.shape[1])) + ks
                    top = np.argsort(-imp)[:25]
                    print("   top gain:", [(names[j] if j >= X.shape[1] else f"c{j}", round(float(imp[j]))) for j in top])
        if ks:
            del Xa
        res[a] = zz
        print(f"  {a:10s} ({len(ks):3d} cols) global {AUC(y, zz):.5f}  within {within_auc(y, zz):.5f}  "
              f"mem {[round(x, 2) for x in mem()]}", flush=True)
    uu, inv = np.unique(u, return_inverse=True); rng = np.random.default_rng(0)
    wts = [np.bincount(rng.integers(0, len(uu), len(uu)), minlength=len(uu))[inv] for _ in range(150)]
    base_auc = {a: np.array([AUC(y, res[a], sample_weight=w) for w in wts]) for a in res}
    for ref in ("none", "q11"):
        for a in res:
            if a in ("none", ref):
                continue
            d = base_auc[a] - base_auc[ref]
            print(f"  {a:10s} vs {ref:4s}: {AUC(y, res[a]) - AUC(y, res[ref]):+.5f}  boot {d.mean():+.5f} "
                  f"[{np.percentile(d, 2.5):+.5f}, {np.percentile(d, 97.5):+.5f}]  P(>0) {np.mean(d > 0):.2f}", flush=True)
    np.savez("data/r5l_q23_resid_va.npz", **{a: v.astype(F32) for a, v in res.items()})
