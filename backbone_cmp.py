import numpy as np, lightgbm as lgb, sys
from sklearn.metrics import roc_auc_score
cols = open("data/cols.txt").read().split("\n"); j = cols.index("postF_pclick")
lg = lambda p: np.log(np.clip(p, 1e-7, 1 - 1e-7) / (1 - np.clip(p, 1e-7, 1 - 1e-7)))
P = dict(objective="binary", learning_rate=0.015, num_leaves=31, min_data_in_leaf=1000, feature_fraction=0.4,
         bagging_fraction=0.8, bagging_freq=1, lambda_l2=10, verbose=-1, num_threads=12, seed=1, feature_pre_filter=False)
out = {}
for pre in sys.argv[1:]:
    Xtr, ytr, Xva, yva = (np.load(f"data/{pre}{k}.npy") for k in ("Xtr", "ytr", "Xva", "yva"))
    m = lgb.train(P, lgb.Dataset(Xtr, ytr, init_score=lg(Xtr[:, j])), 1500)
    out[pre] = 1 / (1 + np.exp(-(m.predict(Xva, raw_score=True) + lg(Xva[:, j])))); np.save(f"data/{pre}bb_va.npy", out[pre])
    print(f"{pre}: backbone LightGBM {roc_auc_score(yva, out[pre]):.5f}   structural alone {roc_auc_score(yva, Xva[:, j]):.5f}", flush=True)
a, b = out[sys.argv[1]], out[sys.argv[2]]; y = yva; ne = len(y) // 10; Y = y.reshape(ne, 10); rng = np.random.default_rng(0); d = []
for _ in range(200):
    i = rng.integers(0, ne, ne); d.append(roc_auc_score(Y[i].ravel(), b.reshape(ne, 10)[i].ravel()) - roc_auc_score(Y[i].ravel(), a.reshape(ne, 10)[i].ravel()))
print(f"{sys.argv[2]} vs {sys.argv[1]}: paired {np.mean(d):+.5f} (95% CI {np.percentile(d, 2.5):+.5f} .. {np.percentile(d, 97.5):+.5f})")
