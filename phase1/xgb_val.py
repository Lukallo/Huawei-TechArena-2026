import numpy as np, xgboost as xgb, time
from sklearn.metrics import roc_auc_score
cols = open("data/cols.txt").read().split("\n"); j = cols.index("postF_pclick")
Xtr, ytr = np.load("data/psk_Xtr.npy"), np.load("data/psk_ytr.npy")
Xva, yva = np.load("data/psk_Xva.npy"), np.load("data/psk_yva.npy")
lg = lambda p: np.log(np.clip(p, 1e-7, 1 - 1e-7) / (1 - np.clip(p, 1e-7, 1 - 1e-7)))
t = time.time()
dtr = xgb.DMatrix(Xtr, ytr, base_margin=lg(Xtr[:, j])); dva = xgb.DMatrix(Xva, base_margin=lg(Xva[:, j]))
del Xtr
P = dict(objective="binary:logistic", eval_metric="auc", tree_method="hist", max_depth=6, eta=0.03, subsample=0.8,
         colsample_bytree=0.5, min_child_weight=200, reg_lambda=20, nthread=12, seed=7)
m = xgb.train(P, dtr, 1200)
p = m.predict(dva, output_margin=True); p = 1 / (1 + np.exp(-p))
np.save("data/psk_xgb_va.npy", p)
print(f"XGBoost (backbone base_margin): val AUC {roc_auc_score(yva, p):.5f}  ({time.time() - t:.0f}s)")
