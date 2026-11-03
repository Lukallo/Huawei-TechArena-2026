#!/usr/bin/env python3
"""box3 pre-test batch 10 (G7, transpose of G5): item CTR within the user's segment (users clustered by exposure profile or L1 taste),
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
rc = r_click[pre].astype(float)
i_imp = np.bincount(bi, minlength=NI).astype(float); i_clk = np.bincount(bi, weights=rc, minlength=NI)
ctr0 = (i_clk + 0.0629 * 20) / (i_imp + 20)
# user exposure profile = mean item factor over pre-C4 impressions (dims 1-19)
Pb = np.zeros((NU, 19)); np.add.at(Pb, bu, Fi[bi, 1:20]); Eu = Pb / np.maximum(np.bincount(bu, minlength=NU), 1)[:, None]
Eu = Eu / (np.linalg.norm(Eu, axis=1, keepdims=True) + 1e-9)
Pn = P / (np.linalg.norm(P, axis=1, keepdims=True) + 1e-9)
act = np.bincount(bu, minlength=NU) >= 20


def seg_cols(useg, K, tag, kap=10):
    k = useg[bu] * NI + bi
    n = pd.Series(1.0, index=k).groupby(level=0).sum(); c = pd.Series(rc, index=k).groupby(level=0).sum()
    q = useg[vu] * NI + vi
    nn = n.reindex(q).fillna(0).values; cc_ = c.reindex(q).fillna(0).values
    D[f"{tag}_ctr"] = (cc_ + kap * ctr0[vi]) / (nn + kap); D[f"{tag}_lift"] = np.log(D[f"{tag}_ctr"] / ctr0[vi]); D[f"{tag}_n"] = nn
    gb = D.groupby("e"); D[f"{tag}_rk"] = gb[f"{tag}_lift"].rank(pct=True); D[f"{tag}_dmax"] = D[f"{tag}_lift"] - gb[f"{tag}_lift"].transform("max")
    return [f"{tag}_{x}" for x in ("ctr", "lift", "n", "rk", "dmax")]


UE, UT = {}, {}
for K in (10, 20, 50, 100):
    km = MiniBatchKMeans(K, n_init=3, random_state=0, batch_size=8192).fit(Eu[act]); UE[K] = seg_cols(km.predict(Eu), K, f"ue{K}")
for K in (10, 20, 50, 100):
    km = MiniBatchKMeans(K, n_init=3, random_state=0, batch_size=8192).fit(Pn[act]); UT[K] = seg_cols(km.predict(Pn), K, f"ut{K}")
say("columns ready")



def wauc(s_):
    S = np.asarray(s_).reshape(-1, 10); Yv = y.reshape(-1, 10); h = Yv.sum(1) == 1; S, Yv = S[h], Yv[h]
    ps = (S * Yv).sum(1, keepdims=True); return float(((S < ps).sum(1) + 0.5 * ((S == ps).sum(1) - 1)).mean() / 9)


for t in list(UE.values()) + list(UT.values()):
    print(f"standalone {t[1]:10s} within {wauc(D[t[1]].values):.4f}")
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
arms = [("ue10..100", sum(UE.values(), [])), ("ut10..100", sum(UT.values(), [])), ("ue+ut", sum(UE.values(), []) + sum(UT.values(), [])),
        ("G6 (ref)", G6), ("G6 + ue + ut", G6 + sum(UE.values(), []) + sum(UT.values(), []))]
for name, cols in arms:
    for R in (250, 500):
        oo = cv(cols, R); print(f"{name:22s} R{R} vs calib {roc_auc_score(y, oo) - a0:+.5f} folds {np.round(fa(oo) - f0, 5)}", flush=True)
np.save("box/work/box3/g7_cols.npy", D.drop(columns="e").values.astype(np.float32))
open("box/work/box3/g7_names.txt", "w").write("\n".join(D.columns[1:]))
say("done")
