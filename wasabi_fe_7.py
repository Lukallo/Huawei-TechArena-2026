"""Fresh-eyes diag 7 (Fable): duplicate-click weighting in the Rocchio user profile. Production builds the user
context from the click log with duplicates summed (A.sum_duplicates in get_ft_log), so an item clicked k times
gets weight k. Under MNL with a small repeat bonus, the k-th click on the same item adds little new taste direction.
Profile q_u = sum_i k_ui^a v_i over unique clicked items before C (train clicks + warm-up history clicks), a in
{0, 0.5, 1}; item vectors = the C4 SVD init (data/r7_real/r7_prep.npz Vn, 14 dims) and its 8-dim head.
Within-event AUC of cos(q_u, v_j) on the pool's VAL_DAY=4 rows, on non-repeat candidates (taste generalisation) and
on all rows; then the best arm as a residual column over the r6_rg blend.
"""
import json
import time

import numpy as np
from scipy.stats import norm, rankdata
from sklearn.metrics import roc_auc_score as AUC

t0 = time.time()
T0, DAY = 1737331200, 86400
C = T0 + 4 * DAY
T = dict(np.load("data/train.npz"))
P = dict(np.load("data/pool/pool_r6_rg.npz"))
Vn = np.load("data/r7_real/r7_prep.npz")["Vn"].astype(np.float64)
NI = 50000; NU = int(np.load("data/meta.npz")["n_users"])
R = P["va_rowidx"]; y = P["y_va"].astype(np.int8); n = len(R)
r_ev, r_item, r_click = T["r_ev"], T["r_item"], T["r_click"]
e_user, e_ts, h_off, h_item, h_ts = T["e_user"], T["e_ts"], T["h_off"], T["h_item"], T["h_ts"]
# click log before C: train clicks + every history entry with ts < C (dedup on user, item, minute)
m = (r_click == 1) & (e_ts[r_ev] < C)
hu = np.repeat(e_user, np.diff(h_off)); hm = h_ts < C
u_ = np.r_[e_user[r_ev[m]], hu[hm]].astype(np.int64); i_ = np.r_[r_item[m], h_item[hm]].astype(np.int64)
t_ = np.r_[e_ts[r_ev[m]], h_ts[hm]] // 60
key = np.unique((u_ * NI + i_) * 100000 + (t_ - t_.min()))
ui = key // 100000
uk, kc = np.unique(ui, return_counts=True)
cu, ci = uk // NI, uk % NI
print(f"unique (u,i) clicked pairs {len(uk):,}; share with k>1 {np.mean(kc>1):.3f}; clicks in duplicates "
      f"{kc[kc>1].sum()/kc.sum():.3f}  [{time.time()-t0:.0f}s]", flush=True)
vev = r_ev[R]; vu = e_user[vev].astype(np.int64); vi = r_item[R].astype(np.int64)
qk = vu * NI + vi
j = np.minimum(np.searchsorted(uk, qk), len(uk) - 1); isrep = uk[j] == qk
ue, inv = np.unique(vev, return_inverse=True)


def within(yy, z, mask):
    # mean over events with a click in mask of the clicked row's normalised rank among mask rows of the event
    out = []
    idx = np.flatnonzero(mask)
    e = inv[idx]; o = np.lexsort((z[idx], e)); idx, e = idx[o], e[o]
    st = np.r_[0, np.flatnonzero(np.diff(e) != 0) + 1]; cnt = np.diff(np.r_[st, len(idx)])
    pos = np.arange(len(idx)) - np.repeat(st, cnt)
    rr = pos / np.maximum(np.repeat(cnt, cnt) - 1, 1)
    ok = (yy[idx] == 1) & (np.repeat(cnt, cnt) > 1)
    return rr[ok].mean()


res = {}
for nm, V in (("svd14", Vn), ("svd8", Vn[:, :8])):
    Vu = V / np.maximum(np.linalg.norm(V, axis=1, keepdims=True), 1e-9)
    for a in (0.0, 0.5, 1.0):
        w = kc.astype(np.float64) ** a
        Q = np.zeros((NU, V.shape[1]))
        np.add.at(Q, cu, w[:, None] * Vu[ci])
        Qn = Q / np.maximum(np.linalg.norm(Q, axis=1, keepdims=True), 1e-9)
        sc = (Qn[vu] * Vu[vi]).sum(1)
        res[(nm, a)] = sc
        print(f"{nm} a={a}: within non-repeat {within(y, sc, ~isrep):.5f}  within all {within(y, sc, np.ones(n, bool)):.5f}"
              f"  global {AUC(y, sc):.5f}  [{time.time()-t0:.0f}s]", flush=True)
