"""Fresh-eyes diag 5 (Fable): exposure x taste interaction and slate group crowding, residual over the r6_rg blend.
Exposure columns from data/r7_real/r7_eval.npz (label-free, pre-C4 impressions + the val target slates, as production
x_all). Arms:
  xg   candidate group log-share lpi, grp, win, pop
  xc   crowding: other slate items in the candidate's group, rank of lpi inside the slate, slate mean lpi
  xi   explicit products z0*lpi, z0*grp, z0*win (taste x exposure multiplicative form)
Same LightGBM residual frame as wasabi_fe_2.py (init_score = probit rank of the blend, 2 folds by user).
"""
import json
import time

import numpy as np
from scipy.stats import norm, rankdata
from sklearn.metrics import roc_auc_score as AUC

t0 = time.time()
T = dict(np.load("data/train.npz"))
P = dict(np.load("data/pool/pool_r6_rg.npz"))
X7 = dict(np.load("data/r7_real/r7_eval.npz"))
W = json.load(open("data/pool/pool_r6_rg.json"))["weights"]
R = P["va_rowidx"]; y = P["y_va"].astype(np.int8); n = len(R)
s = np.zeros(n)
for k, w in W.items():
    s += w * rankdata(P["va_" + k]) / n
z0 = norm.ppf(rankdata(s) / (n + 1))
ev = T["r_ev"][R]; it = T["r_item"][R]; u = T["e_user"][ev].astype(np.int64)
vev, Cv = X7["vev"], X7["Cv"]
pos_ev = {int(e): k for k, e in enumerate(vev)}
k_ev = np.array([pos_ev.get(int(e), -1) for e in ev])
print("pool rows mapped to r7 val events:", (k_ev >= 0).mean(), flush=True)
ok = k_ev >= 0
slot = np.full(n, -1)
slot[ok] = np.argmax(Cv[k_ev[ok]] == it[ok, None], axis=1)
okk = ok & (Cv[np.maximum(k_ev, 0), np.maximum(slot, 0)] == it)
print("candidate match:", okk.mean(), flush=True)
kk, sl = np.maximum(k_ev, 0), np.maximum(slot, 0)


def col(a):
    out = np.full(n, np.nan); out[okk] = a[kk[okk], sl[okk]]; return out


lpi, grp, win, pop = col(X7["lpi"]), col(X7["grp"]), col(X7["win"]), col(X7["pop"])
lab = X7["lab4"]; G = np.maximum(lab[Cv], 0)
same = (G[:, :, None] == G[:, None, :]).sum(2) - 1
nsame = col(same.astype(float))
lr = np.argsort(np.argsort(-X7["lpi"], 1), 1).astype(float); lrank = col(lr)
smean = col(np.repeat(X7["lpi"].mean(1, keepdims=True), 10, 1))
arms = {"xg": [lpi, grp, win, pop], "xc": [nsame, lrank, smean, lpi], "xi": [z0 * lpi, z0 * grp, z0 * win]}
import lightgbm as lgb
fold = (u * 2654435761 % 1000003) % 2
quart = (u * 40503 % 1000033) % 4


def run(cols, seeds=(0, 1)):
    X = np.column_stack([z0] + cols).astype(np.float32)
    zz = np.zeros(n)
    for sd in seeds:
        prm = dict(objective="binary", learning_rate=0.03, num_leaves=15, min_data_in_leaf=1000,
                   bagging_fraction=0.8, bagging_freq=1, lambda_l2=10, verbose=-1, num_threads=4, seed=sd)
        for f in (0, 1):
            tr, te = fold != f, fold == f
            mdl = lgb.train(prm, lgb.Dataset(X[tr], y[tr], init_score=z0[tr]), 250)
            zz[te] += (mdl.predict(X[te], raw_score=True) + z0[te]) / len(seeds)
    return zz


zc = run([]); ac = AUC(y, zc)
print(f"control {ac:.5f} (base {AUC(y, z0):.5f}) [{time.time()-t0:.0f}s]", flush=True)
for a, cols in arms.items():
    za = run(cols); d = AUC(y, za) - ac
    dq = [AUC(y[quart == q], za[quart == q]) - AUC(y[quart == q], zc[quart == q]) for q in range(4)]
    print(f"arm {a}: {d:+.5f} quarters {[round(v, 5) for v in dq]} [{time.time()-t0:.0f}s]", flush=True)
