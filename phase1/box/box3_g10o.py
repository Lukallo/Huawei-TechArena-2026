#!/usr/bin/env python3
"""box3 pre-test batch 14: user x exposure-group affinity as a choice residual (OUT-OF-SAMPLE: L1 fitted at C2, residuals sum y - p over the user\x27s clicked events in [C2, C4),\np from a taste-only softmax on unit L1 cos with MLE beta; in-sample), shrunk, on top of G6. Derived from batch 13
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
C2 = C4 - 2 * 86400; FIT2 = g["fit"](C2)
Pn_ = FIT2["P"].astype(np.float64); Pn_ = Pn_ / (np.linalg.norm(Pn_, axis=1, keepdims=True) + 1e-9)
Qo = FIT2["Q"].astype(np.float64); Qo = Qo / (np.linalg.norm(Qo, axis=1, keepdims=True) + 1e-9)
ev_rows = np.argsort(r_ev, kind="stable").reshape(-1, 10)
evs = np.flatnonzero((e_ts >= C2) & (e_ts < C4)); R = ev_rows[evs]; Yc = r_click[R].astype(float); clicked = Yc.sum(1) == 1
R, Yc = R[clicked], Yc[clicked]; uu = r_user[R[:, 0]].astype(np.int64); ii = r_item[R].astype(np.int64)
cosm = np.einsum("ek,ejk->ej", Pn_[uu], Qo[ii])
best = None
for b_ in np.arange(2, 16, 0.5):
    z = b_ * cosm; z = z - z.max(1, keepdims=True); p = np.exp(z); p /= p.sum(1, keepdims=True)
    ll = np.log((p * Yc).sum(1)).sum(); best = (ll, b_, p) if best is None or ll > best[0] else best
_, beta, pm = best; say(f"beta {beta}")
resid = (Yc - pm).ravel(); ur = np.repeat(uu, 10)
cols_aff = []
for K in (20, 40):
    G = KMeans(K, n_init=4, random_state=0).fit(Fi[top, 1:20]).predict(Fi[:, 1:20])
    k = ur * K + G[ii.ravel()]; q = vu * K + G[vi]
    sr = pd.Series(resid, index=k).groupby(level=0).sum().reindex(q).fillna(0).values
    nn = pd.Series(1.0, index=k).groupby(level=0).sum().reindex(q).fillna(0).values
    for kap in (5, 20):
        nm = f"aff{K}_k{kap}"; D[nm] = sr / (nn + kap); cols_aff.append(nm)
        gb = D.groupby("e"); D[nm + "_rk"] = gb[nm].rank(pct=True); cols_aff.append(nm + "_rk")
    D[f"aff{K}_n"] = nn; cols_aff.append(f"aff{K}_n")
cols_rec = cols_aff
UE, UT = {0: cols_aff}, {}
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
arms = [("G6 (ref)", G6), ("choice-residual affinity alone", cols_aff), ("G6 + affinity", G6 + cols_aff)]
for name, cols in arms:
    for R in (250, 500):
        oo = cv(cols, R); print(f"{name:22s} R{R} vs calib {roc_auc_score(y, oo) - a0:+.5f} folds {np.round(fa(oo) - f0, 5)}", flush=True)
np.save("box/work/box3/g10o_cols.npy", D.drop(columns="e").values.astype(np.float32))
open("box/work/box3/g10o_names.txt", "w").write("\n".join(D.columns[1:]))
say("done")
