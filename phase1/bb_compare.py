import numpy as np, lightgbm as lgb, sys
from sklearn.metrics import roc_auc_score
pre_old, col_old, pre_new, col_new = sys.argv[1:5]
lgt = lambda p: np.log(np.clip(p, 1e-7, 1 - 1e-7) / (1 - np.clip(p, 1e-7, 1 - 1e-7)))
P = dict(objective="binary", learning_rate=0.015, num_leaves=31, min_data_in_leaf=1000, feature_fraction=0.4, bagging_fraction=0.8,
         bagging_freq=1, lambda_l2=10, verbose=-1, num_threads=12, seed=1, feature_pre_filter=False)
out = {}
for pre, col in ((pre_old, col_old), (pre_new, col_new)):
    cols = open(f"data/{pre}cols.txt").read().split("\n"); j = cols.index(col)
    Xtr, ytr, Xva, y = (np.load(f"data/{pre}{k}.npy") for k in ("Xtr", "ytr", "Xva", "yva"))
    m = lgb.train(P, lgb.Dataset(Xtr, ytr, init_score=lgt(Xtr[:, j])), 1500)
    out[pre] = 1 / (1 + np.exp(-(m.predict(Xva, raw_score=True) + lgt(Xva[:, j])))); np.save(f"data/{pre}bb_va.npy", out[pre])
    print(f"{pre} backbone({col}): {roc_auc_score(y, out[pre]):.5f}   structural alone {roc_auc_score(y, Xva[:, j]):.5f}", flush=True)
    del Xtr
a, b = out[pre_old], out[pre_new]; ne = len(y) // 10; Y = y.reshape(ne, 10); rng = np.random.default_rng(0); d = []
for _ in range(200):
    i = rng.integers(0, ne, ne); d.append(roc_auc_score(Y[i].ravel(), b.reshape(ne, 10)[i].ravel()) - roc_auc_score(Y[i].ravel(), a.reshape(ne, 10)[i].ravel()))
print(f"NEW vs OLD: paired {np.mean(d):+.5f} (95% CI {np.percentile(d, 2.5):+.5f} .. {np.percentile(d, 97.5):+.5f})")
