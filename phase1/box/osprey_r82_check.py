#!/usr/bin/env python3
"""osprey R82 independent check: identical LightGBM trained on the untruncated K24 cache (box/work/k24) vs the HIST_CUT=1 cache
(box/work/k24hc), BOTH scored on k24hc's TRUNCATED val (eval-like) and on k24's untruncated val. Same params, rounds, seeds."""
import lightgbm as lgb
import numpy as np
from sklearn.metrics import roc_auc_score
A, B = "box/work/k24/", "box/work/k24hc/"
ya = np.load(A + "v_ytr.npy"); yb = np.load(B + "v_ytr.npy"); yv = np.load(B + "v_yva.npy"); assert (ya == yb).all() and (np.load(A + "v_yva.npy") == yv).all()
Xva_hc = np.load(B + "v_Xva.npy"); Xva_un = np.load(A + "v_Xva.npy")
prm = dict(objective="binary", learning_rate=0.05, num_leaves=63, min_data_in_leaf=500, feature_fraction=0.5, bagging_fraction=0.8,
           bagging_freq=1, lambda_l2=10, verbose=-1, num_threads=48)
res = {}
for nm, D in (("trained untruncated (k24)", A), ("trained truncated (k24hc)", B)):
    X = np.load(D + "v_Xtr.npy", mmap_mode="r"); ds = lgb.Dataset(np.asarray(X, np.float32), ya, free_raw_data=True)
    for sd in (1, 2):
        m = lgb.train(dict(prm, seed=sd), ds, 400)
        for g, n in ((200, "200"), (400, "400")):
            res[(nm, sd, n, "hc")] = roc_auc_score(yv, m.predict(Xva_hc, num_iteration=g))
            res[(nm, sd, n, "un")] = roc_auc_score(yv, m.predict(Xva_un, num_iteration=g))
    del ds, X
for n in ("200", "400"):
    for v in ("hc", "un"):
        a = np.mean([res[("trained untruncated (k24)", s, n, v)] for s in (1, 2)]); b = np.mean([res[("trained truncated (k24hc)", s, n, v)] for s in (1, 2)])
        print(f"{n} rounds, scored on {'TRUNCATED (eval-like)' if v == 'hc' else 'untruncated'} val: untrunc-trained {a:.5f}  trunc-trained {b:.5f}  d {b - a:+.5f}")
print("R82_CHECK_DONE")
