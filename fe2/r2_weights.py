"""Density-ratio weights: domain classifier eval-vs-(va|d6) on label-free event features -> per-event weight p/(1-p) (clipped).
Saves fe2/r2_w.npz with w_va (va_rowidx row order) and w_d6 (box5_d6_rows order)."""
import numpy as np, lightgbm as lgb
from sklearn.model_selection import cross_val_predict, StratifiedKFold
from sklearn.metrics import roc_auc_score
f = np.load("fe2/r2_feats.npz"); t = np.load("data/train.npz"); rev = t["r_ev"]; z = np.load("data/r8/pool_r6_rg.npz")
CUT = {"va": 4, "d6": 6, "ev": 7}
def X(n):
    c = CUT[n]; npr = f[f"{n}_nprior"].astype(float)
    return np.c_[np.log1p(npr), f[f"{n}_nhist"], f[f"{n}_gap"], f[f"{n}_d_last_ev"], f[f"{n}_d_last_clk"], f[f"{n}_hour"]]
out = {}
for n, rows in (("va", z["va_rowidx"]), ("d6", np.load("data/r8/d6/box5_d6_rows.npy"))):
    Xa, Xb = X(n), X("ev"); Xall = np.r_[Xa, Xb]; d = np.r_[np.zeros(len(Xa)), np.ones(len(Xb))]
    m = lgb.LGBMClassifier(n_estimators=200, learning_rate=0.05, num_leaves=31, min_child_samples=200, verbose=-1)
    p = cross_val_predict(m, Xall, d, cv=StratifiedKFold(4, shuffle=True, random_state=0), method="predict_proba")[:, 1]
    print(n, "domain AUC", round(roc_auc_score(d, p), 4))
    pa = p[:len(Xa)]; w = pa / (1 - pa) * len(Xa) / len(Xb); w = np.clip(w, 0, np.quantile(w, 0.99)); w /= w.mean()
    print(n, "ESS frac", round(w.sum() ** 2 / (w ** 2).sum() / len(w), 3))
    m.fit(Xall, d); print(n, "importance", dict(zip(["lognp","nhist","gap","dlev","dlclk","hour"], m.booster_.feature_importance("gain").round(0))))
    evs = f[f"{n}_evs"]; out[f"w_{n}"] = w[np.searchsorted(evs, rev[rows])]
np.savez("fe2/r2_w.npz", **out)
