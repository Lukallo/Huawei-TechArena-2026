import numpy as np, xgboost as xgb, polars as pl, glob
from scipy.stats import rankdata
cols = open("data/cols.txt").read().split("\n")
Xtr, ytr, Xev = np.load("data/final_Xtr.npy"), np.load("data/final_ytr.npy"), np.load("data/final_Xev.npy")
assert Xtr.shape[1] == Xev.shape[1]
# the final cache was written by the v17 run (PSKIP config): locate postF_pclick by matching the validation cache width
tags = ["ui_hrs_since_shown", "ui_shown_noclick", "ui_first_exposure", "i_hrs_since_shown", "ev_n_seen_before", "u_pool_size"]
vcols = cols if len(cols) == Xtr.shape[1] else (cols[:Xtr.shape[1]] if cols[Xtr.shape[1]:] == tags else None)
assert vcols is not None, f"column list ({len(cols)}) does not match final cache ({Xtr.shape[1]})"
j = vcols.index("postF_pclick")
lg = lambda p: np.log(np.clip(p, 1e-7, 1 - 1e-7) / (1 - np.clip(p, 1e-7, 1 - 1e-7)))
dtr = xgb.DMatrix(Xtr, ytr, base_margin=lg(Xtr[:, j])); dev = xgb.DMatrix(Xev, base_margin=lg(Xev[:, j])); del Xtr
P = dict(objective="binary:logistic", tree_method="hist", max_depth=6, eta=0.03, subsample=0.8, colsample_bytree=0.5,
         min_child_weight=200, reg_lambda=20, nthread=12, seed=7)
p = xgb.train(P, dtr, 1320).predict(dev, output_margin=True)
E = np.load("data/eval.npz"); rows = np.load("data/final_Rev.npy")
xg = pl.DataFrame({"rowid": E["r_rowid"][rows], "xg": rankdata(p) / len(p)})
nn_r = np.mean([rankdata(np.load(f)) for f in sorted(glob.glob("data/nn_ev_seed*.npy"))], 0)
nn = pl.DataFrame({"rowid": E["r_rowid"][rows], "nn": rankdata(nn_r) / len(nn_r)})
lgb_ = pl.read_csv("submission_v16_pskip.csv").rename({"predicted_probability": "lg"})
jn = lgb_.join(nn, on="rowid").join(xg, on="rowid"); assert jn.height == 529390
s = 0.55 * rankdata(jn["lg"].to_numpy()) / jn.height + 0.30 * jn["nn"].to_numpy() + 0.15 * jn["xg"].to_numpy()
s = (s - s.min()) / (s.max() - s.min())
pl.DataFrame({"rowid": jn["rowid"], "predicted_probability": s}).write_csv("submission_v20_xgb15.csv")
print("wrote submission_v20_xgb15.csv")
