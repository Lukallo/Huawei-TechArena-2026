import numpy as np, lightgbm as lgb
from sklearn.metrics import roc_auc_score
cols = open("data/cols.txt").read().split("\n"); j = cols.index("hrs_since_cut")
Xtr, ytr = np.load("data/v4_Xtr.npy"), np.load("data/v4_ytr.npy")
Xva, yva = np.load("data/v4_Xva.npy"), np.load("data/v4_yva.npy")
bins = np.array([0, 6, 24, 48, 72, 1e9])
def lag_weights(h_tr, h_target):
    pt = np.histogram(h_tr, bins)[0] / len(h_tr); pe = np.histogram(h_target, bins)[0] / len(h_target)
    w = np.clip(pe / np.maximum(pt, 1e-9), 0.5, 3.0)
    print("  bin weights:", np.round(w, 2))
    return w[np.clip(np.searchsorted(bins, h_tr, side="right") - 1, 0, len(w) - 1)]
P = dict(objective="binary", learning_rate=0.03, num_leaves=31, min_data_in_leaf=1000, feature_fraction=0.4,
         bagging_fraction=0.8, bagging_freq=1, lambda_l2=10, verbose=-1, num_threads=12, seed=1, feature_pre_filter=False)
print("train lag:", np.round(np.histogram(Xtr[:, j], bins)[0] / len(Xtr), 3), " val lag:", np.round(np.histogram(Xva[:, j], bins)[0] / len(Xva), 3))
w = lag_weights(Xtr[:, j], Xva[:, j])
p0 = lgb.train(P, lgb.Dataset(Xtr, ytr), 1000).predict(Xva)
p1 = lgb.train(P, lgb.Dataset(Xtr, ytr, weight=w), 1000).predict(Xva)
print(f"unweighted {roc_auc_score(yva, p0):.5f}  lag-reweighted {roc_auc_score(yva, p1):.5f}")
h = Xva[:, j]
for lo, hi in [(0, 24), (24, 48), (48, 1e9)]:
    m = (h >= lo) & (h < hi); print(f"  {lo}-{hi}h: {roc_auc_score(yva[m], p0[m]):.4f} -> {roc_auc_score(yva[m], p1[m]):.4f}")
# paired bootstrap on the difference
ne = len(yva) // 10; Y, A, B = yva.reshape(ne, 10), p0.reshape(ne, 10), p1.reshape(ne, 10); rng = np.random.default_rng(0); d = []
for _ in range(200):
    i = rng.integers(0, ne, ne); d.append(roc_auc_score(Y[i].ravel(), B[i].ravel()) - roc_auc_score(Y[i].ravel(), A[i].ravel()))
print(f"paired diff {np.mean(d):+.5f}  95% CI {np.percentile(d, 2.5):+.5f} .. {np.percentile(d, 97.5):+.5f}")
