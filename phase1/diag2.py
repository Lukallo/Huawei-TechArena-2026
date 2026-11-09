import numpy as np, lightgbm as lgb
from sklearn.metrics import roc_auc_score
Xtr, ytr = np.load("data/Xtr.npy"), np.load("data/ytr.npy")
Xva, yva = np.load("data/Xva.npy"), np.load("data/yva.npy")
cols = open("data/cols.txt").read().split("\n")
P = dict(objective="binary", learning_rate=0.03, num_leaves=31, min_data_in_leaf=1000, feature_fraction=0.4,
         bagging_fraction=0.8, bagging_freq=1, lambda_l2=10, verbose=-1, num_threads=12)
bst = lgb.train(P, lgb.Dataset(Xtr, ytr), 1500)
p = bst.predict(Xva); np.save("data/pva.npy", p)
print("combined params AUC", round(roc_auc_score(yva, p), 5))
Y = yva.reshape(-1, 10); Pm = p.reshape(-1, 10); has = Y.max(1) == 1
r = Pm.argsort(1).argsort(1)
print("within-event AUC", round(float(r[has][Y[has] == 1].mean() / 9), 4), " top-1", round(float((r[has][Y[has] == 1] == 9).mean()), 3))
print("event has-click AUC (sum of preds)", round(roc_auc_score(has, Pm.sum(1)), 4))
print("calibration: mean pred", Pm.mean().round(4), "actual", Y.mean().round(4), "| mean per-event sum", Pm.sum(1).mean().round(3), "click-event rate", has.mean().round(3))
# self-consistency: simulate labels from the model's own probabilities (at most one click per event)
rng = np.random.default_rng(0); aucs = []
S = np.minimum(Pm.sum(1), 0.999)
for _ in range(20):
    clk = rng.random(len(S)) < S
    j = (rng.random(len(S))[:, None] > np.cumsum(Pm / Pm.sum(1, keepdims=True), 1)).sum(1)
    ys = np.zeros_like(Pm); ys[np.where(clk)[0], np.minimum(j[clk], 9)] = 1
    aucs.append(roc_auc_score(ys.ravel(), p))
print(f"expected AUC if our probabilities were the truth: {np.mean(aucs):.4f} ± {np.std(aucs):.4f}  (actual {roc_auc_score(yva, p):.4f})")
