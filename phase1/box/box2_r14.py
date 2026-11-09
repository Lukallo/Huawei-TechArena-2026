#!/usr/bin/env python3
"""box2 R14 pre-test (laptop 3 Nov 07:15): three small raw-data signals as residuals over combo10bag4's val side.

Blocks (VAL rows = the r6_rg pool rows, each user's first event at/after C4; leak rule: only data before C4 plus the row's own
slate and own history):
  A skip split : nskip_nc / nskip_other = prior shows of (user, item) in train events with e_ts < C4, split by whether that
                 event had no click or another item was clicked (production has ui_shown_noclick only).
  B slate comp : same20 / same40 = other slate items in the row's exposure group (k-means K=20/40 on the r5b_expo-style item
                 SVD at C4: unique pre-C4 impressions + the first scored slate per user, row/col^0.5 normalised, factor 0
                 dropped, unit rows); slate_sim = row's factor . leave-one-out mean of its 9 slate-mates.
  C full repeat: nall_out = (user, item) clicks over pre-C4 labels + histories of the user's pre-C4 events + the scored event's
                 own history (dedup by (u, i, t)), minus the in-window count (the 20-entry own history), so only the delta.
Test: house halves (gate.py: default_rng(0), 2 reps x 2 event halves). Base = combo10bag4 val side, calibrated on the train
half by a 1-d logistic fit -> LightGBM init_score; LightGBM (lr 0.03, 15 leaves, min_data 1000, 250 rounds) on the block only;
AUC(test half) minus AUC(base); a Gaussian-noise block is the control. Report per block, all, and net of noise.
"""
import os
import sys
import time

import lightgbm as lgb
import numpy as np
import pandas as pd
import scipy.sparse as sp
from scipy.sparse.linalg import svds
from sklearn.cluster import KMeans
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

t0 = time.time(); say = lambda *a: print(f"[{time.time() - t0:6.0f}s]", *a, flush=True)
BASE = sys.argv[1] if len(sys.argv) > 1 else "../fm2/box2_combo10bag4_va.npy"
T0, DAY = 1737331200, 86400; C4 = T0 + 4 * DAY
T = np.load("data/train.npz"); P = np.load("adx/pool_rg/pool_r6_rg.npz")
vri = P["va_rowidx"].astype(np.int64); y = P["y_va"].astype(int)
r_ev, r_user, r_item, r_click = T["r_ev"], T["r_user"].astype(np.int64), T["r_item"].astype(np.int64), T["r_click"]
e_ts, e_user, h_off, h_item, h_ts = T["e_ts"], T["e_user"].astype(np.int64), T["h_off"], T["h_item"].astype(np.int64), T["h_ts"]
r_ts = e_ts[r_ev]
NU = int(max(r_user.max(), e_user.max())) + 1; NI = int(r_item.max()) + 1
ev_va = r_ev[vri]; u_va = r_user[vri]; i_va = r_item[vri]
assert (ev_va.reshape(-1, 10) == ev_va.reshape(-1, 10)[:, :1]).all() and (e_ts[ev_va] >= C4).all()
base = np.load(BASE).astype(np.float64); assert len(base) == len(vri)
say(f"val rows {len(vri):,}, events {len(vri) // 10:,}, base AUC {roc_auc_score(y, base):.5f}")
pre = r_ts < C4

# ---- A: skip split over pre-C4 shows of (user, item)
ev_has = np.zeros(len(e_ts), bool); ev_has[r_ev[r_click == 1]] = True
m = pre & (r_click == 0)
key = r_user[m] * NI + r_item[m]; nc = ~ev_has[r_ev[m]]
s_nc = pd.Series(nc.astype(np.int32)).groupby(key).sum(); s_ot = pd.Series((~nc).astype(np.int32)).groupby(key).sum()
kva = u_va * NI + i_va
A = np.column_stack([s_nc.reindex(kva).fillna(0).values, s_ot.reindex(kva).fillna(0).values]).astype(np.float32)
say(f"A: nskip_nc>0 {np.mean(A[:, 0] > 0):.4f}, nskip_other>0 {np.mean(A[:, 1] > 0):.4f}")

# ---- B: exposure-group slate composition (item SVD at C4, as r5b_expo / family.py core())
first = np.zeros(len(vri), bool)   # pool val rows are already each user's first scored slate
first[:] = True
su = np.r_[r_user[pre], u_va[first]]; si = np.r_[r_item[pre], i_va[first]]
k = np.unique(su * NI + si); Lu, Li = k // NI, k % NI
M = sp.csr_matrix((np.ones(len(Lu), np.float32), (Lu, Li)), shape=(NU, NI))
rr = np.asarray(M.sum(1)).ravel(); cc = np.asarray(M.sum(0)).ravel()
Mn = sp.diags(1 / np.maximum(rr, 1) ** 0.5) @ M @ sp.diags(1 / np.maximum(cc, 1) ** 0.5)
_, s, Vt = svds(Mn.astype(np.float64), k=24, random_state=0)
o = np.argsort(-s); Fi = (Vt[o].T * np.sqrt(s[o]))[:, 1:]
Fi = (Fi / (np.linalg.norm(Fi, axis=1, keepdims=True) + 1e-9)).astype(np.float32)
top = np.argsort(-np.bincount(r_item[pre], minlength=NI))[:8000]
lab = {K: KMeans(K, n_init=3, random_state=0).fit(Fi[top]).predict(Fi) for K in (20, 40)}
S10 = i_va.reshape(-1, 10)
Bc = {}
for K in (20, 40):
    L = lab[K][S10]; Bc[f"same{K}"] = ((L[:, :, None] == L[:, None, :]).sum(2) - 1).ravel()
E = Fi[S10]; loo = (E.sum(1, keepdims=True) - E) / 9
Bc["slate_sim"] = np.einsum("ejk,ejk->ej", E, loo).ravel()
B = np.column_stack([Bc["same20"], Bc["same40"], Bc["slate_sim"]]).astype(np.float32)
say(f"B: same20 mean {B[:, 0].mean():.3f}, same40 mean {B[:, 1].mean():.3f}, slate_sim mean {B[:, 2].mean():.4f}")

# ---- C: full-record repeat count minus in-window count
hev = np.repeat(np.arange(len(e_ts)), np.diff(h_off))
hpre = e_ts[hev] < C4                                   # histories of pre-C4 events (their entries are < their e_ts < C4)
lab_m = pre & (r_click == 1)
rec = pd.DataFrame({"u": np.r_[e_user[hev][hpre], r_user[lab_m]], "i": np.r_[h_item[hpre], r_item[lab_m]],
                    "t": np.r_[h_ts[hpre], r_ts[lab_m]]})
own_ev = ev_va[::10]
own_rows = np.concatenate([np.arange(h_off[e], h_off[e + 1]) for e in own_ev])
own_e = np.repeat(own_ev, np.diff(h_off)[own_ev])
own = pd.DataFrame({"u": e_user[own_e], "i": h_item[own_rows], "t": h_ts[own_rows]})
full = pd.concat([rec, own]).drop_duplicates()
nall = full.groupby(["u", "i"]).size()
inw = own.groupby(["u", "i"]).size()
idx = pd.MultiIndex.from_arrays([u_va, i_va])
C = (nall.reindex(idx).fillna(0).values - inw.reindex(idx).fillna(0).values).astype(np.float32)[:, None]
say(f"C: nall_out>0 {np.mean(C[:, 0] > 0):.4f} (out-of-window repeats)")

# ---- honest residual test on the house halves
rng = np.random.default_rng(0); halves = []
for rep in range(2):
    h = np.repeat(rng.random(len(y) // 10) < 0.5, 10); halves += [h, ~h]
noise = np.random.default_rng(7).standard_normal((len(y), 2)).astype(np.float32)
blocks = {"A_skipsplit": A, "B_slate": B, "C_fullrep": C, "ALL": np.hstack([A, B, C]), "noise": noise}
HEADS = {"lgb_reg": dict(objective="binary", learning_rate=0.05, num_leaves=4, min_data_in_leaf=5000, feature_fraction=1.0,
                        bagging_fraction=0.8, bagging_freq=1, lambda_l2=50, verbose=-1, num_threads=int(os.environ.get("NT", 32)), seed=0),
         "linear": None}
for head, prm in HEADS.items():
    res = {}
    for nm, X in blocks.items():
        d = []
        for tr in halves:
            te = ~tr
            if prm is None:   # linear logistic residual: base + standardised block columns (log1p for the counts)
                Xs = np.column_stack([base, np.sign(X) * np.log1p(np.abs(X))]); mu, sd = Xs[tr].mean(0), Xs[tr].std(0) + 1e-9
                lr = LogisticRegression(C=1.0, max_iter=500).fit((Xs[tr] - mu) / sd, y[tr]); p = lr.decision_function((Xs[te] - mu) / sd)
            else:
                lr = LogisticRegression(C=1e6, max_iter=200).fit(base[tr, None], y[tr])
                bst = lgb.train(prm, lgb.Dataset(X[tr], y[tr], init_score=lr.decision_function(base[tr, None])), 100)
                p = lr.decision_function(base[te, None]) + bst.predict(X[te], raw_score=True)
            d.append(roc_auc_score(y[te], p) - roc_auc_score(y[te], base[te]))
        res[nm] = np.array(d)
        say(f"[{head}] {nm:12s}: {res[nm].mean():+.5f} folds {np.round(res[nm], 5).tolist()} ({int((res[nm] > 0).sum())}/4)")
    for nm in ("A_skipsplit", "B_slate", "C_fullrep", "ALL"):
        ok = res[nm].mean() >= 5e-5 and (res[nm] > 0).sum() >= 3 and res[nm].mean() > res["noise"].mean() + 5e-5
        say(f"VERDICT [{head}] {nm:12s}: raw {res[nm].mean():+.5f} ({int((res[nm] > 0).sum())}/4), noise {res['noise'].mean():+.5f}"
            f" -> {'PASS' if ok else 'KILL'} (bar: raw >= +0.00005 3/4 AND above noise by +0.00005)")
