import numpy as np, lightgbm as lgb
from scipy.stats import rankdata
from sklearn.metrics import roc_auc_score
Xtr, ytr = np.load("data/rate_Xtr.npy"), np.load("data/rate_ytr.npy")
Xva, yva = np.load("data/rate_Xva.npy"), np.load("data/rate_yva.npy")
base = dict(objective="binary", bagging_freq=1, lambda_l2=10, verbose=-1, num_threads=12, feature_pre_filter=False)
rng = np.random.default_rng(0)
ne = len(yva) // 10; Y = yva.reshape(ne, 10)
def paired(a, b):
    d = []
    r = np.random.default_rng(1)
    for _ in range(200):
        i = r.integers(0, ne, ne); d.append(roc_auc_score(Y[i].ravel(), b.reshape(ne, 10)[i].ravel()) - roc_auc_score(Y[i].ravel(), a.reshape(ne, 10)[i].ravel()))
    return f"{np.mean(d):+.5f} (95% CI {np.percentile(d, 2.5):+.5f} .. {np.percentile(d, 97.5):+.5f})"
# current production bag: 2 configs x 2 seeds
prod = []
for cf, n in ((dict(num_leaves=31, min_data_in_leaf=1000, feature_fraction=0.4, learning_rate=0.03, bagging_fraction=0.8), 1500),
              (dict(num_leaves=63, min_data_in_leaf=500, feature_fraction=0.5, learning_rate=0.02, bagging_fraction=0.8), 1200)):
    for sd in (1, 2):
        prod.append(rankdata(lgb.train({**base, **cf, "seed": sd}, lgb.Dataset(Xtr, ytr), n).predict(Xva)))
p_prod = np.mean(prod, 0); print(f"production bag (4): {roc_auc_score(yva, p_prod):.5f}", flush=True)
# diverse bag: negative downsampling (keep all positives, 50% of negatives) + different feature subsets and depths
div = []
cfgs = [dict(num_leaves=31, min_data_in_leaf=1000, feature_fraction=0.3, learning_rate=0.03, bagging_fraction=0.7),
        dict(num_leaves=15, min_data_in_leaf=2000, feature_fraction=0.6, learning_rate=0.04, bagging_fraction=0.7),
        dict(num_leaves=127, min_data_in_leaf=500, feature_fraction=0.3, learning_rate=0.02, bagging_fraction=0.7, lambda_l2=50),
        dict(num_leaves=63, min_data_in_leaf=1000, feature_fraction=0.5, learning_rate=0.03, bagging_fraction=0.7, extra_trees=True)]
for k, cf in enumerate(cfgs):
    keep = (ytr == 1) | (rng.random(len(ytr)) < 0.5)
    m = lgb.train({**base, **cf, "seed": 10 + k}, lgb.Dataset(Xtr[keep], ytr[keep]), 1200 if cf["num_leaves"] < 100 else 600)
    div.append(rankdata(m.predict(Xva)))
    print(f"  diverse model {k}: {roc_auc_score(yva, div[-1]):.5f}", flush=True)
p_div = np.mean(div, 0); p_all = np.mean(prod + div, 0)
print(f"diverse bag (4): {roc_auc_score(yva, p_div):.5f}  vs production paired {paired(p_prod, p_div)}")
print(f"all 8 models:    {roc_auc_score(yva, p_all):.5f}  vs production paired {paired(p_prod, p_all)}")
np.save("data/bag2_val.npy", np.vstack([p_prod, p_div, p_all]))
