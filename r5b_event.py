"""H-c: dedicated event-level P(any click) model, recombined with the GBDT's within-event shares.
Event features = mean/max/min/std over the 10 rows of all 141 pipeline features + the GBDT's own row preds
(cross-fitted is not available for train, so only features). Train on pt2wb train events, validate VAL_DAY=4."""
import numpy as np, lightgbm as lgb
from sklearn.metrics import roc_auc_score as A
D = "data/pt2wb_"
Xtr = np.load(D + "Xtr.npy", mmap_mode="r"); ytr = np.load(D + "ytr.npy"); Xva = np.load(D + "Xva.npy", mmap_mode="r"); yva = np.load(D + "yva.npy")
pva = np.load(D + "pva_lgb.npy").astype(float)
def agg(X):
    n = X.shape[0] // 10; out = []
    for s in range(0, n, 20000):
        Z = np.asarray(X[s * 10:(s + 20000) * 10], dtype=np.float32).reshape(-1, 10, X.shape[1])
        out.append(np.concatenate([Z.mean(1), Z.max(1), Z.min(1), Z.std(1)], 1))
    return np.concatenate(out)
Etr, Eva = agg(Xtr), agg(Xva)
htr = ytr.reshape(-1, 10).max(1); hva = yva.reshape(-1, 10).max(1)
prm = dict(objective="binary", learning_rate=0.03, num_leaves=63, min_data_in_leaf=200, feature_fraction=0.5,
           bagging_fraction=0.8, bagging_freq=1, lambda_l2=10, verbose=-1, num_threads=12)
m = lgb.train(prm, lgb.Dataset(Etr, htr), 1500, valid_sets=[lgb.Dataset(Eva, hva)], callbacks=[lgb.early_stopping(100, verbose=False)])
pe = m.predict(Eva, num_iteration=m.best_iteration)
P = pva.reshape(-1, 10); S = P.sum(1); sh = P / S[:, None]
print("GBDT implied event AUC", A(hva, S), " dedicated event model", A(hva, pe), "iters", m.best_iteration)
print("global: GBDT", A(yva, pva), " P_any_new x share", A(yva, (pe[:, None] * sh).ravel()))
for a in (0.25, 0.5, 0.75):
    lz = (1 - a) * np.log(S / (1 - S + 1e-9)) + a * np.log(pe / (1 - pe))
    q = 1 / (1 + np.exp(-lz)); print(f"  logit mix a={a}: event {A(hva, q):.4f} global {A(yva, (q[:, None] * sh).ravel()):.5f}")
