#!/usr/bin/env python3
"""box3 pre-test: posterior-variance columns of the L1 signed ALS (lit scan 2, #3) as a residual over the kept blend.

Fits magpie's L1 (mg_l1_sals.py fit(), read from origin/loop-magpie, unmodified) at C4; Sigma_u = G_u^-1, Sigma_i = G_i^-1
(normal matrices incl. ridge). Per pool val row: mu = p.q, var = p' Sigma_i p + q' Sigma_u q (+ trace term), z = mu/sqrt(var).
Arms (cross-fitted LightGBM residual from the kept blend's calibrated init_score, gate folds; same harness as resmine):
  M  = L1 mean columns (dot, cos)                -> expected ~0 (L1 is kept)
  MV = M + var, var_i, var_u, z, mu+var/2, and within-event rank / gap-to-max of z and var
  python box/box3_postvar.py       env: K A LAM WS SW INIT (defaults = mg_l1b: K16 A0.3 LAM3 WS0.1 SW20 svd)
"""
import os
import subprocess
import time

import lightgbm as lgb
import numpy as np
import pandas as pd
from scipy.stats import norm
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

for k, v in dict(K="16", A="0.3", LAM="3", WS="0.1", SW="20", INIT="svd", POOL="adx/pool_rg/pool_r6_rg.npz").items():
    os.environ.setdefault(k, v)
src = subprocess.run(["git", "show", os.environ.get("MG_SALS_REF", "089c3b0") + ":mg_l1_sals.py"], capture_output=True, text=True, check=True).stdout
g = {"__name__": "mg_l1"}; exec(src.split("def event_features")[0], g)
t0 = time.time(); C4 = g["C4"]; NI, NU, K, LAM = g["NI"], g["NU"], g["K"], g["LAM"]
F = g["fit"](C4)
P, Q, Gu = F["P"].astype(np.float64), F["Q"].astype(np.float64), F["G"].astype(np.float64)
# item normal matrices against the final P (same cells and weights as fit())
pos, skp = F["pos"], F["skp"]
U = np.concatenate([pos // NI, skp // NI]).astype(np.int32); I = np.concatenate([pos % NI, skp % NI]).astype(np.int32)
Wt = np.concatenate([np.ones(len(pos)), float(os.environ["WS"]) * np.ones(len(skp))])
import scipy.sparse as sp
Wi = sp.csr_matrix((Wt, (I, U)), shape=(NI, NU))
Gi = np.asarray(Wi @ (P[:, :, None] * P[:, None, :]).reshape(NU, -1)).reshape(NI, K, K); Gi[:, np.arange(K), np.arange(K)] += LAM
Si = np.linalg.inv(Gi); Su = np.linalg.inv(Gu)
print(f"Sigma done [{time.time()-t0:.0f}s]", flush=True)

T = np.load("data/train.npz"); Z = np.load("adx/pool_rg/pool_r6_rg.npz")
y = Z["y_va"].astype(int); vri = Z["va_rowidx"]; ev = T["r_ev"][vri]
fold = (ev.astype(np.int64) * np.int64(2654435761) % 2**32) % 4
u, it = T["r_user"][vri], T["r_item"][vri]
p, q = P[u], Q[it]
mu = (p * q).sum(1)
var_i = np.einsum("nk,nkl,nl->n", p, Si[it], p); var_u = np.einsum("nk,nkl,nl->n", q, Su[u], q)
tr = np.einsum("nkl,nlk->n", Si[it], Su[u])
var = var_i + var_u + tr
cos = mu / (np.linalg.norm(p, axis=1) * np.linalg.norm(q, axis=1) + 1e-9)
D = pd.DataFrame(dict(e=ev, dot=mu, cos=cos, var=var, var_i=var_i, var_u=var_u, z=mu / np.sqrt(var), opt=mu + var / 2))
gg = D.groupby("e")
for c in ["z", "var", "dot"]:
    D[f"{c}_rk"] = gg[c].rank(pct=True); D[f"{c}_dmax"] = D[c] - gg[c].transform("max")


def wauc(s):
    S = s.reshape(-1, 10); Y = y.reshape(-1, 10); h = Y.sum(1) == 1; S, Y = S[h], Y[h]; ps = (S * Y).sum(1, keepdims=True)
    return float(((S < ps).sum(1) + 0.5 * ((S == ps).sum(1) - 1)).mean() / 9)


assert (np.diff(ev.reshape(-1, 10), axis=1) == 0).all()
for c in ["dot", "cos", "z", "opt", "var"]:
    print(f"standalone {c:4s} AUC {roc_auc_score(y, D[c]):.5f} within {wauc(D[c].values):.4f}")
print("corr(var, item clicks)", np.corrcoef(np.log1p(var_i), np.log1p(F['cnt']['i_clk'][it]))[0, 1].round(3))

base = np.load("box/work/box3/base_kept_va.npy")
zb = norm.ppf((pd.Series(base).rank().values - 0.5) / len(base))
lse = pd.Series(base).groupby(ev).transform("sum").values
ZB = np.c_[zb, zb ** 2, base - pd.Series(base).groupby(ev).transform("max").values, np.log(lse)]
PRM = dict(objective="binary", learning_rate=0.01, num_leaves=31, min_data_in_leaf=400, feature_fraction=0.8,
           bagging_fraction=0.8, bagging_freq=1, lambda_l2=10, num_threads=int(os.environ.get("NT", 48)), verbose=-1)
fa = lambda s: np.array([roc_auc_score(y[fold == f], s[fold == f]) for f in range(4)])


def cv(cols, rounds):
    oof = np.zeros(len(y))
    for f in range(4):
        trn, te = fold != f, fold == f
        lr = LogisticRegression(C=100, max_iter=500).fit(ZB[trn], y[trn])
        i_tr, i_te = lr.decision_function(ZB[trn]), lr.decision_function(ZB[te])
        if not cols:
            oof[te] = i_te; continue
        b = lgb.train(PRM, lgb.Dataset(D.loc[trn, cols].values, y[trn], init_score=i_tr), rounds)
        oof[te] = i_te + b.predict(D.loc[te, cols].values, raw_score=True)
    return oof


M = ["dot", "cos", "dot_rk", "dot_dmax"]; MV = M + ["var", "var_i", "var_u", "z", "opt", "z_rk", "z_dmax", "var_rk", "var_dmax"]
o0 = cv([], 0); print(f"calib {roc_auc_score(y, o0):.5f}")
for R in (100, 250):
    om, omv = cv(M, R), cv(MV, R)
    print(f"R{R}: M {roc_auc_score(y, om) - roc_auc_score(y, o0):+.5f}  MV {roc_auc_score(y, omv) - roc_auc_score(y, o0):+.5f}"
          f"  MV-M {roc_auc_score(y, omv) - roc_auc_score(y, om):+.5f} folds {np.round(fa(omv) - fa(om), 5)}", flush=True)
np.save("box/work/box3/postvar_cols.npy", D[MV].values.astype(np.float32))
print(f"done [{time.time()-t0:.0f}s]")
