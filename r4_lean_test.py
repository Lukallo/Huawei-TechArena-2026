#!/usr/bin/env python3
"""Round 4, test H-LEAN: a per-user popularity lean in the slate sampler that goes with a per-user popularity
preference in the click.

Diagnostic (train, all days): the mean log-impression count of a user's non-repeat candidates has split-half
reliability 0.76 (odd vs even events), and inside clicked slates the clicked item's popularity relative to its slate
rises with that lean (low-lean users click relatively unpopular items, high-lean users popular ones).

Stack test: residual LightGBM from init_score = logit(pva_lgb) on the 141 pipeline features plus the lean features,
2-fold by user, paired user bootstrap against the no-extra arm (same setup as small_levers.py).
Every input is pre-cutoff train slates/clicks or the target slate itself, so it exists for eval rows.

  N_THREADS=4 python r4_lean_test.py
"""
import os

import lightgbm as lgb
import numpy as np
from sklearn.metrics import roc_auc_score

T0, DAY = 1737331200, 86400
c = T0 + 4 * DAY
F32 = np.float32
T = np.load("data/train.npz")
NI = 50000
r_ev, r_user, r_item, y_all = T["r_ev"], T["r_user"].astype(np.int64), T["r_item"].astype(np.int64), T["r_click"]
e_ts = T["e_ts"]; r_ts = e_ts[r_ev]; NU = int(r_user.max()) + 1
flags = np.load("data/round4/reshow_rowflags.npz")
rep = flags["in_vis"] | flags["old"]          # candidate already clicked by this user before the event

R = np.load("data/spec/pt2tsn24_Rva.npy"); y = np.load("data/spec/pt2tsn24_yva.npy").astype(np.float64)
X = np.load("data/spec/pt2tsn24_Xva.npy", mmap_mode="r"); base = np.load("data/spec/pt2tsn24_pva_lgb.npy")
assert (r_ts[R] >= c).all()

pre = r_ts < c
imp = np.bincount(r_item[pre], minlength=NI).astype(np.float64)
li = np.log(imp + 1)
li_row = li[r_item]
# per-user lean from pre-cutoff non-repeat candidates
m = pre & ~rep
s1 = np.bincount(r_user[m], li_row[m], minlength=NU); n1 = np.bincount(r_user[m], minlength=NU).astype(np.float64)
mu_all = li_row[m].mean()
K = 40.0                                         # shrinkage pseudo-count (within-user sd 0.75 vs between-user 0.115)
lean = (s1 + K * mu_all) / (n1 + K)
# per-user popularity preference from pre-cutoff clicked slates: clicked item's log-imp minus its slate mean
ev_mu = np.bincount(r_ev, li_row, minlength=len(e_ts)) / 10
dl = li_row - ev_mu[r_ev]
mc = pre & (y_all == 1) & ~rep
s2 = np.bincount(r_user[mc], dl[mc], minlength=NU); n2 = np.bincount(r_user[mc], minlength=NU).astype(np.float64)
pref = s2 / (n2 + 5.0)

u = r_user[R]
F = {
    "u_lean": lean[u] - mu_all,
    "u_lean_n": n1[u],
    "c_dl": dl[R],                               # candidate log-imp vs its own slate (target slate: eval-available)
    "slate_lean": ev_mu[r_ev[R]] - mu_all,
    "c_dl_x_lean": dl[R] * (lean[u] - mu_all),
    "u_pop_pref": pref[u],
    "c_dl_x_pref": dl[R] * pref[u],
}
logit = lambda p: np.log(np.clip(p, 1e-7, 1 - 1e-7) / (1 - np.clip(p, 1e-7, 1 - 1e-7)))
users = u; fold = (users * 2654435761 % 1000003) % 2
prm = dict(objective="binary", learning_rate=0.02, num_leaves=31, min_data_in_leaf=500, feature_fraction=0.5,
           bagging_fraction=0.8, bagging_freq=1, lambda_l2=10, verbose=-1, num_threads=int(os.environ.get("N_THREADS", 4)))
z0 = logit(base)
Xb = np.asarray(X, dtype=F32)
arms = {"none": [], "lean": ["u_lean", "u_lean_n", "c_dl", "slate_lean", "c_dl_x_lean"],
        "lean+pref": list(F)}
out = {}
for a, names in arms.items():
    Xa = np.column_stack([Xb] + [F[k].astype(F32)[:, None] for k in names]) if names else Xb
    z = np.empty(len(y))
    for f in (0, 1):
        tr, te = fold != f, fold == f
        mdl = lgb.train(prm, lgb.Dataset(Xa[tr], y[tr], init_score=z0[tr]), 300)
        z[te] = mdl.predict(Xa[te], raw_score=True) + z0[te]
    out[a] = z
    print(f"  {a:10s} residual AUC {roc_auc_score(y, z):.5f}  (base {roc_auc_score(y, base):.5f})", flush=True)
    del Xa

uu, inv = np.unique(users, return_inverse=True); rng = np.random.default_rng(0)
wts = [np.bincount(rng.integers(0, len(uu), len(uu)), minlength=len(uu))[inv] for _ in range(150)]
for a in ("lean", "lean+pref"):
    d = [roc_auc_score(y, out[a], sample_weight=w) - roc_auc_score(y, out["none"], sample_weight=w) for w in wts]
    print(f"{a:10s} vs none: {np.mean(d):+.5f} [{np.percentile(d, 2.5):+.5f}, {np.percentile(d, 97.5):+.5f}]")
np.savez("data/round4/lean_val_z.npz", **out)
