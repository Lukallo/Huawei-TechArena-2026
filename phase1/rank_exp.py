import numpy as np, lightgbm as lgb, glob
from scipy.stats import rankdata
from sklearn.metrics import roc_auc_score
Xtr, ytr = np.load("data/Xtr.npy"), np.load("data/ytr.npy")
Xva, yva = np.load("data/Xva.npy"), np.load("data/yva.npy")
lg = rankdata(np.load("data/pva.npy"))
nn = np.mean([rankdata(np.load(f)) for f in sorted(glob.glob("data/nn_va_seed[1-4].npy"))], 0)
base = 0.35 * nn + 0.65 * lg
print(f"current v9-style blend: {roc_auc_score(yva, base):.5f}", flush=True)
# LambdaRank on clicked events only (no-click events carry no ranking information)
Ytr = ytr.reshape(-1, 10); keep = np.repeat(Ytr.max(1) == 1, 10)
P = dict(objective="lambdarank", learning_rate=0.03, num_leaves=31, min_data_in_leaf=1000, feature_fraction=0.4,
         bagging_fraction=0.8, bagging_freq=1, lambda_l2=10, verbose=-1, num_threads=12, eval_at=[10],
         lambdarank_truncation_level=10)
d = lgb.Dataset(Xtr[keep], ytr[keep], group=np.full(keep.sum() // 10, 10))
rk = lgb.train(P, d, 1200).predict(Xva)
R = rk.reshape(-1, 10); Y = yva.reshape(-1, 10); has = Y.max(1) == 1
def within(S):
    S = S.reshape(-1, 10)[has]; sc = S[Y[has] == 1][:, None]
    return float(((S < sc).sum(1) + 0.5 * ((S == sc).sum(1) - 1)).mean() / 9)
print(f"within-event AUC: binary LGBM {within(np.load('data/pva.npy')):.4f}  lambdarank {within(rk):.4f}  blend {within(base):.4f}")
# combine: ranking score decides order within the event, binary/blend decides the event's level
lev = np.repeat(np.log(base.reshape(-1, 10).astype(float)).mean(1), 10)
for w in (0.1, 0.2, 0.35, 0.5):
    print(f"  rank-average + lambdarank w={w}: {roc_auc_score(yva, (1 - w) * base + w * rankdata(rk)):.5f}", flush=True)
# within-event softmax of lambdarank scores times event-level click propensity from the blend
z = R - R.max(1, keepdims=True); sm = np.exp(z) / np.exp(z).sum(1, keepdims=True)
evp = base.reshape(-1, 10).sum(1, keepdims=True)
for t in (0.5, 1.0):
    z2 = R * t; z2 -= z2.max(1, keepdims=True); sm = np.exp(z2) / np.exp(z2).sum(1, keepdims=True)
    comb = (sm * (rankdata(evp.ravel()) / len(evp))[:, None]).ravel()
    print(f"  softmax(lambdarank*{t}) x event-propensity: {roc_auc_score(yva, comb):.5f}  |  blended 50/50 with base: {roc_auc_score(yva, 0.5 * rankdata(comb) + 0.5 * base):.5f}", flush=True)
