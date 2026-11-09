#!/usr/bin/env python3
"""box3 pre-test batch 13: group-level recency (exposure-group shares of the last 1/3/5/10 clicks, K20/K40) on top of G6.
Derived from batch 11 (user-side profiles over item partitions: popularity deciles, per-user CTR in taste clusters / exposure groups; on top of G6). Derived from batch 10 (G7, transpose of G5): item CTR within the user's segment (users clustered by exposure profile or L1 taste),
shrunk to the item's overall CTR; pre-C4 train rows only. Based on batch 9: extensions of G5 (user's click share of the candidate's group), residual over the kept blend.
  E = exposure groups at several resolutions (K 10/20/40/80 together; G5 used K20 alone)
  T = taste groups: k-means on L1 signed-ALS item vectors at C4 (unit, K16), K 32/128/512: the user's smoothed click share of
      the candidate's taste cluster (a histogram taste estimate, multi-modal by construction)
Same harness as resmine/laptop3 (cross-fitted LightGBM residual from the kept blend's calibrated init, gate folds).
"""
import os
import subprocess
import sys
import time

import lightgbm as lgb
import numpy as np
import pandas as pd
import scipy.sparse as sp
from scipy.sparse.linalg import svds
from scipy.stats import norm
from sklearn.cluster import KMeans, MiniBatchKMeans
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

t0 = time.time(); C4 = 1737676800; NU, NI = 54456, 50000
say = lambda *a: print(f"[{time.time()-t0:5.0f}s]", *a, flush=True)
T = np.load("data/train.npz"); E = np.load("data/eval.npz"); Z = np.load("adx/pool_rg/pool_r6_rg.npz")
r_ev, r_user, r_item, r_click = T["r_ev"], T["r_user"], T["r_item"], T["r_click"]
e_user, e_ts, h_off, h_item, h_ts = T["e_user"], T["e_ts"], T["h_off"], T["h_item"], T["h_ts"]
y = Z["y_va"].astype(int); vri = Z["va_rowidx"]; ev = r_ev[vri]; vu = r_user[vri].astype(np.int64); vi = r_item[vri].astype(np.int64)
fold = (ev.astype(np.int64) * np.int64(2654435761) % 2**32) % 4
pre = (e_ts < C4)[r_ev]
bu, bi = r_user[pre].astype(np.int64), r_item[pre].astype(np.int64)
# clicks before C4 (train + histories of train and eval, deduped)
hu = np.r_[np.repeat(e_user, np.diff(h_off)), np.repeat(E["e_user"], np.diff(E["h_off"]))]
hi = np.r_[h_item, E["h_item"]]; ht = np.r_[h_ts, E["h_ts"]]; hk = ht < C4; ck = pre & (r_click == 1)
cl = pd.DataFrame({"u": np.r_[hu[hk], r_user[ck]], "i": np.r_[hi[hk], r_item[ck]], "t": np.r_[ht[hk], e_ts[r_ev[ck]]]}).drop_duplicates()
cu_, ci_ = cl.u.values.astype(np.int64), cl.i.values.astype(np.int64)
n_clk_u = np.bincount(cu_, minlength=NU).astype(float); n_imp_u = np.bincount(bu, minlength=NU).astype(float)

# exposure basis (r5b recipe)
key = np.unique(np.r_[bu * NI + bi, vu * NI + vi]); Lu, Li = key // NI, key % NI
M = sp.csr_matrix((np.ones(len(Lu), np.float32), (Lu, Li)), shape=(NU, NI))
r = np.asarray(M.sum(1)).ravel(); cc = np.asarray(M.sum(0)).ravel()
Mn = sp.diags(1 / np.maximum(r, 1) ** 0.5) @ M @ sp.diags(1 / np.maximum(cc, 1) ** 0.5)
_, s, Vt = svds(Mn.astype(np.float64), k=24, random_state=0); o = np.argsort(-s)
Fi = Vt[o].T * np.sqrt(s[o]); Fi = Fi / (np.linalg.norm(Fi, axis=1, keepdims=True) + 1e-9)
top = np.argsort(-np.bincount(bi, minlength=NI))[:8000]
# L1 taste vectors at C4
for k_, v_ in dict(K="16", A="0.3", LAM="3", WS="0.1", SW="20", INIT="svd", POOL="adx/pool_rg/pool_r6_rg.npz").items():
    os.environ.setdefault(k_, v_)
src = subprocess.run(["git", "show", os.environ.get("MG_SALS_REF", "089c3b0") + ":mg_l1_sals.py"], capture_output=True, text=True, check=True).stdout
g = {"__name__": "mg_l1"}; exec(src.split("def event_features")[0], g)
FIT = g["fit"](C4); Q = FIT["Q"].astype(np.float64); P = FIT["P"].astype(np.float64); Qn = Q / (np.linalg.norm(Q, axis=1, keepdims=True) + 1e-9)
say("bases ready")

D = pd.DataFrame({"e": ev})
grp20 = KMeans(20, n_init=4, random_state=0).fit(Fi[top, 1:20]).predict(Fi[:, 1:20])
grp40 = KMeans(40, n_init=4, random_state=0).fit(Fi[top, 1:20]).predict(Fi[:, 1:20])
cls = cl.sort_values(["u", "t"]); su = cls.u.values.astype(np.int64); si = cls.i.values.astype(np.int64)
end = np.searchsorted(su, np.arange(NU), "right"); start = np.searchsorted(su, np.arange(NU), "left")
cols_rec = []
for G, tag in ((grp20, "r20"), (grp40, "r40")):
    gs = G[si]
    for k in (1, 3, 5, 10):
        lo = np.maximum(end[vu] - k, start[vu]); n = end[vu] - lo
        cnt = np.zeros(len(vu))
        for g_ in range(G.max() + 1):
            cs = np.r_[0, np.cumsum(gs == g_)]; m = G[vi] == g_
            cnt[m] = cs[end[vu][m]] - cs[lo[m]]
        D[f"{tag}_last{k}"] = (cnt + 0.05) / (n + 1); cols_rec.append(f"{tag}_last{k}")
    D[f"{tag}_lastis"] = (G[vi] == np.where(end[vu] > start[vu], gs[np.maximum(end[vu] - 1, 0)], -1)).astype(float); cols_rec.append(f"{tag}_lastis")
UE, UT = {0: cols_rec}, {}
say("columns ready")



def wauc(s_):
    S = np.asarray(s_).reshape(-1, 10); Yv = y.reshape(-1, 10); h = Yv.sum(1) == 1; S, Yv = S[h], Yv[h]
    ps = (S * Yv).sum(1, keepdims=True); return float(((S < ps).sum(1) + 0.5 * ((S == ps).sum(1) - 1)).mean() / 9)


for t in list(UE.values()) + list(UT.values()):
    [print(f"standalone {c_:16s} within {wauc(D[c_].values):.4f}") for c_ in t]
base = np.load("box/work/box3/base_kept_va.npy")
zb = norm.ppf((pd.Series(base).rank().values - 0.5) / len(base))
ZB = np.c_[zb, zb ** 2, base - pd.Series(base).groupby(ev).transform("max").values, np.log(pd.Series(base).groupby(ev).transform("sum").values)]
fa = lambda s_: np.array([roc_auc_score(y[fold == f], s_[fold == f]) for f in range(4)])


def cv(cols, R=250):
    P = dict(objective="binary", learning_rate=0.01, num_leaves=7, min_data_in_leaf=2000, feature_fraction=0.8,
             bagging_fraction=0.8, bagging_freq=1, lambda_l2=10, num_threads=int(os.environ.get("NT", 90)), verbose=-1)
    oof = np.zeros(len(y))
    for f in range(4):
        tr, te = fold != f, fold == f; m = LogisticRegression(C=100, max_iter=500).fit(ZB[tr], y[tr])
        a, b = m.decision_function(ZB[tr]), m.decision_function(ZB[te])
        if not cols:
            oof[te] = b; continue
        bst = lgb.train(P, lgb.Dataset(D.loc[tr, cols].values, y[tr], init_score=a), R)
        oof[te] = b + bst.predict(D.loc[te, cols].values, raw_score=True)
    return oof


o0 = cv([]); a0 = roc_auc_score(y, o0); f0 = fa(o0)
G6 = list(np.loadtxt("box/work/box3/g6_names.txt", dtype=str)); g6 = np.load("box/work/box3/g6_cols.npy")
for j, nme in enumerate(G6):
    D[nme] = g6[:, j]
arms = [("G6 (ref)", G6), ("recency group shares alone", cols_rec), ("G6 + recency group shares", G6 + cols_rec)]
for name, cols in arms:
    for R in (250, 500):
        oo = cv(cols, R); print(f"{name:22s} R{R} vs calib {roc_auc_score(y, oo) - a0:+.5f} folds {np.round(fa(oo) - f0, 5)}", flush=True)
np.save("box/work/box3/g9_cols.npy", D.drop(columns="e").values.astype(np.float32))
open("box/work/box3/g9_names.txt", "w").write("\n".join(D.columns[1:]))
say("done")
