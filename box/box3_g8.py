#!/usr/bin/env python3
"""box3 pre-test batch 11 (user-side profiles over item partitions: popularity deciles, per-user CTR in taste clusters / exposure groups; on top of G6). Derived from batch 10 (G7, transpose of G5): item CTR within the user's segment (users clustered by exposure profile or L1 taste),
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
i_imp = np.bincount(bi, minlength=NI).astype(float)
i_pop = np.log1p(np.bincount(ci_, minlength=NI).astype(float))          # item click popularity (pre-C4 clicks incl. history)
dec = np.minimum((pd.Series(i_pop).rank(pct=True).values * 10).astype(int), 9)
cols_pop, cols_tctr, cols_ectr = [], [], []
# (1) popularity profile
n_ud = pd.Series(1, index=cu_ * 10 + dec[ci_]).groupby(level=0).size().reindex(vu * 10 + dec[vi]).fillna(0).values
pri = np.bincount(dec[ci_], minlength=10)[dec[vi]] / len(ci_)
D["pop_clk"] = (n_ud + 2 * pri) / (n_clk_u[vu] + 2); D["pop_lift"] = np.log(D.pop_clk / pri)
u_mpop = np.bincount(cu_, weights=i_pop[ci_], minlength=NU) / np.maximum(n_clk_u, 1)
u_spop = np.sqrt(np.maximum(np.bincount(cu_, weights=i_pop[ci_] ** 2, minlength=NU) / np.maximum(n_clk_u, 1) - u_mpop ** 2, 0))
D["pop_gap"] = i_pop[vi] - u_mpop[vu]; D["pop_z"] = D.pop_gap / (u_spop[vu] + 0.3)
gb = D.groupby("e"); D["pop_gap_rk"] = gb["pop_gap"].rank(pct=True); D["pop_absgap_rk"] = D.pop_gap.abs().groupby(D.e).rank(pct=True)
cols_pop = ["pop_clk", "pop_lift", "pop_gap", "pop_z", "pop_gap_rk", "pop_absgap_rk"]


def user_ctr(grp, K, tag, kap=5):
    k = bu * K + grp[bi]; q = vu * K + grp[vi]
    n = pd.Series(1.0, index=k).groupby(level=0).sum().reindex(q).fillna(0).values
    c = pd.Series(rc, index=k).groupby(level=0).sum().reindex(q).fillna(0).values
    u_ctr = (np.bincount(bu, weights=rc, minlength=NU) + 0.0629 * 5) / (np.bincount(bu, minlength=NU) + 5)
    D[f"{tag}_uctr"] = (c + kap * u_ctr[vu]) / (n + kap); D[f"{tag}_ulift"] = np.log(D[f"{tag}_uctr"] / u_ctr[vu])
    gb = D.groupby("e"); D[f"{tag}_ulift_rk"] = gb[f"{tag}_ulift"].rank(pct=True); D[f"{tag}_ulift_dmax"] = D[f"{tag}_ulift"] - gb[f"{tag}_ulift"].transform("max")
    return [f"{tag}_uctr", f"{tag}_ulift", f"{tag}_ulift_rk", f"{tag}_ulift_dmax"]


for K in (32, 128):
    cols_tctr += user_ctr(MiniBatchKMeans(K, n_init=3, random_state=0, batch_size=8192).fit(Qn).predict(Qn), K, f"tq{K}")
for K in (20, 40):
    cols_ectr += user_ctr(KMeans(K, n_init=4, random_state=0).fit(Fi[top, 1:20]).predict(Fi[:, 1:20]), K, f"eq{K}")
UE, UT = {0: cols_pop}, {0: cols_tctr + cols_ectr}
say("columns ready")



def wauc(s_):
    S = np.asarray(s_).reshape(-1, 10); Yv = y.reshape(-1, 10); h = Yv.sum(1) == 1; S, Yv = S[h], Yv[h]
    ps = (S * Yv).sum(1, keepdims=True); return float(((S < ps).sum(1) + 0.5 * ((S == ps).sum(1) - 1)).mean() / 9)


for t in list(UE.values()) + list(UT.values()):
    [print(f"standalone {c_:16s} within {wauc(D[c_].values):.4f}") for c_ in t if c_.endswith(("lift","gap","pop_clk"))]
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
arms = [("G6 (ref)", G6), ("G6 + pop profile", G6 + cols_pop), ("G6 + taste-cluster user CTR", G6 + cols_tctr),
        ("G6 + expo-group user CTR", G6 + cols_ectr), ("G6 + all three", G6 + cols_pop + cols_tctr + cols_ectr)]
for name, cols in arms:
    for R in (250, 500):
        oo = cv(cols, R); print(f"{name:22s} R{R} vs calib {roc_auc_score(y, oo) - a0:+.5f} folds {np.round(fa(oo) - f0, 5)}", flush=True)
np.save("box/work/box3/g8_cols.npy", D.drop(columns="e").values.astype(np.float32))
open("box/work/box3/g8_names.txt", "w").write("\n".join(D.columns[1:]))
say("done")
