import numpy as np, lightgbm as lgb
from sklearn.metrics import roc_auc_score
from scipy.stats import rankdata
Xtr, ytr = np.load("data/Xtr.npy"), np.load("data/ytr.npy")
Xva, yva = np.load("data/Xva.npy"), np.load("data/yva.npy")
cfgs = [dict(num_leaves=31, min_data_in_leaf=1000, feature_fraction=0.4, learning_rate=0.03, n=1500),
        dict(num_leaves=63, min_data_in_leaf=500, feature_fraction=0.5, learning_rate=0.02, n=1200),
        dict(num_leaves=127, min_data_in_leaf=1000, feature_fraction=0.4, learning_rate=0.03, n=450)]
preds = []
for i, cf in enumerate(cfgs):
    n = cf.pop("n")
    for seed in (1, 2):
        P = dict(objective="binary", bagging_fraction=0.8, bagging_freq=1, lambda_l2=10, verbose=-1,
                 num_threads=12, seed=seed, **cf)
        p = lgb.train(P, lgb.Dataset(Xtr, ytr), n).predict(Xva)
        preds.append(rankdata(p))
        print(f"cfg{i} seed{seed}: {roc_auc_score(yva, p):.5f}   running bag: {roc_auc_score(yva, np.mean(preds, 0)):.5f}", flush=True)
