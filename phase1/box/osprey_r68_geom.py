#!/usr/bin/env python3
"""osprey R68 (geometry half): twin vs real under the SAME estimator (R10 w1.5 sphfit, K24 lw, at C3 and C4).
  DATA=<dir with train.npz/eval.npz> V3=<sphfit at C3> V4=<sphfit at C4> [TRUTH=<twin truth.npz>] python box/osprey_r68_geom.py
(1) within-slate cos rank of the clicked item (user = unit mean of the clicked items < C4; first events of users in [C4, C4 + 3 d);
    non-repeat clicked items) - distribution of ranks 1..10, and the mean;
(2) taste persistence: cos of a user's consecutive NEW clicks (time order, < C4), by user click count;
(3) item stability: cos(v_C3 aligned to the C4 frame by orthogonal Procrustes on items with >= 40 clicks, v_C4), by click bin;
    on the twin also cos to the truth at each cut (static truth, so the twin's C3 -> C4 movement is estimation noise);
(4) user stability: cos(user centroid at C3 in the aligned C3 frame, user centroid at C4), by user click bin.
"""
import json
import os

import numpy as np

C3, C4, NU, NI = 1737590400, 1737676800, 54456, 50000
D = os.environ.get("DATA", "data"); T = np.load(f"{D}/train.npz"); E = np.load(f"{D}/eval.npz")
unit = lambda X: X / (np.linalg.norm(X, axis=-1, keepdims=True) + 1e-12)
V3 = unit(np.load(os.environ["V3"]).astype(np.float64)); V4 = unit(np.load(os.environ["V4"]).astype(np.float64))
r_ev, r_user, r_item, r_click, e_ts = T["r_ev"], T["r_user"].astype(np.int64), T["r_item"].astype(np.int64), T["r_click"], T["e_ts"]
hu = np.r_[np.repeat(T["e_user"], np.diff(T["h_off"])), np.repeat(E["e_user"], np.diff(E["h_off"]))].astype(np.int64)
hi = np.r_[T["h_item"], E["h_item"]].astype(np.int64); ht = np.r_[T["h_ts"], E["h_ts"]]
ck = r_click == 1
LU = np.r_[hu, r_user[ck]]; LI = np.r_[hi, r_item[ck]]; LT = np.r_[ht, e_ts[r_ev[ck]]]


def clicks(cut):
    m = LT < cut; u, i, t = LU[m], LI[m], LT[m]; o = np.lexsort((t, i, u)); u, i, t = u[o], i[o], t[o]
    f = np.r_[True, (u[1:] != u[:-1]) | (i[1:] != i[:-1])]; u, i, t = u[f], i[f], t[f]; o = np.lexsort((t, u)); return u[o], i[o], t[o]


u3, i3, _ = clicks(C3); u4, i4, t4 = clicks(C4)
n3i = np.bincount(i3, minlength=NI); n4i = np.bincount(i4, minlength=NI); n4u = np.bincount(u4, minlength=NU)
out = {}
# (1) cos rank of the clicked item, val events
evs = np.flatnonzero((e_ts >= C4) & (e_ts < C4 + 3 * 86400)); evs = evs[np.argsort(e_ts[evs], kind="stable")]
_, f = np.unique(T["e_user"][evs], return_index=True); evs = np.sort(evs[f])
o = np.argsort(r_ev, kind="stable"); Cc = r_item[o].reshape(-1, 10); Yc = r_click[o].reshape(-1, 10).astype(bool)
U4 = np.zeros((NU, 8)); np.add.at(U4, u4, V4[i4]); U4 = unit(U4)
Ce, Ye = Cc[evs], Yc[evs]; ue = T["e_user"][evs].astype(np.int64)
hk = set((u4 * NI + i4).tolist())
keep = Ye.any(1) & (n4u[ue] >= 1)
S = np.einsum("nkd,nd->nk", V4[Ce], U4[ue])
kc = Ye.argmax(1); rep = np.array([ue[j] * NI + Ce[j, kc[j]] in hk for j in range(len(ue))])
keep &= ~rep
rk = 1 + (S[keep] > S[keep, kc[keep]][:, None]).sum(1)
out["cos_rank_hist"] = np.round(np.bincount(rk, minlength=11)[1:] / len(rk), 4).tolist(); out["cos_rank_mean"] = round(float(rk.mean()), 4)
out["cos_rank_n"] = int(len(rk))
# (2) consecutive new clicks
same = u4[1:] == u4[:-1]; cc = (V4[i4[1:]] * V4[i4[:-1]]).sum(1)
nb = n4u[u4[1:]]
out["consec_cos"] = {f"{lo}-{hi}": round(float(cc[same & (nb >= lo) & (nb < hi)].mean()), 4) for lo, hi in ((2, 10), (10, 30), (30, 10 ** 6))}
out["consec_cos_all"] = round(float(cc[same].mean()), 4)
# (3) item stability, Procrustes C3 -> C4 on well-estimated items
anc = (n3i >= 40) & (n4i >= 40); Uu, _, Wt = np.linalg.svd(V3[anc].T @ V4[anc]); R = Uu @ Wt; V3a = unit(V3 @ R)
ci = (V3a * V4).sum(1); bins = ((1, 6), (6, 21), (21, 51), (51, 10 ** 6))
out["item_stab"] = {f"{lo}-{hi}": round(float(ci[(n3i >= lo) & (n3i < hi)].mean()), 4) for lo, hi in bins}
if os.environ.get("TRUTH"):
    Vt = unit(np.load(os.environ["TRUTH"])["V"].astype(np.float64))
    def tcos(Vh, n_):
        Uu_, _, Wt_ = np.linalg.svd(Vt[anc].T @ Vh[anc]); Vr = unit(Vt @ (Uu_ @ Wt_))
        c = (Vr * Vh).sum(1); return {f"{lo}-{hi}": round(float(c[(n_ >= lo) & (n_ < hi)].mean()), 4) for lo, hi in bins}
    out["item_truth_C3"] = tcos(V3, n3i); out["item_truth_C4"] = tcos(V4, n4i)
# (4) user stability
U3 = np.zeros((NU, 8)); np.add.at(U3, u3, V3a[i3]); U3 = unit(U3); n3u = np.bincount(u3, minlength=NU)
cu = (U3 * U4).sum(1)
out["user_stab"] = {f"{lo}-{hi}": round(float(cu[(n3u >= lo) & (n3u < hi)].mean()), 4) for lo, hi in ((1, 6), (6, 21), (21, 51), (51, 10 ** 6))}
print(json.dumps(out, indent=1)); print("R68G_DONE")
