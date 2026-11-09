import sys, time
import numpy as np, lightgbm as lgb
from sklearn.metrics import roc_auc_score
Xtr, ytr = np.load("data/Xtr.npy"), np.load("data/ytr.npy")
Xva, yva = np.load("data/Xva.npy"), np.load("data/yva.npy")
cols = open("data/cols.txt").read().split("\n")
dtr = lgb.Dataset(Xtr, ytr, feature_name=cols, free_raw_data=False)
base = dict(objective="binary", learning_rate=0.03, num_leaves=127, min_data_in_leaf=200, feature_fraction=0.7,
            bagging_fraction=0.8, bagging_freq=1, lambda_l2=10, metric="auc", verbose=-1, num_threads=12)
grid = [dict(), dict(num_leaves=31), dict(num_leaves=255, min_data_in_leaf=500), dict(feature_fraction=0.4),
        dict(min_data_in_leaf=1000), dict(learning_rate=0.015), dict(lambda_l2=50, min_gain_to_split=0.01)]
for g in grid:
    t = time.time(); p_ = {**base, **g}
    bst = lgb.train(p_, dtr, 5000, valid_sets=[lgb.Dataset(Xva, yva, reference=dtr)],
                    callbacks=[lgb.early_stopping(200, verbose=False)])
    print(f"{str(g):55s} AUC {bst.best_score['valid_0']['auc']:.5f} iters {bst.best_iteration} ({time.time()-t:.0f}s)", flush=True)
