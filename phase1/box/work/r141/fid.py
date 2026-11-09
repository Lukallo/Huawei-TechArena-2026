#!/usr/bin/env python3
"""R141 fidelity table: magpie's mg_r1_fidelity.stats() (loop-magpie, read-only copy) on REAL (cached) and each given npz,
plus a shared taste AUC: rank-8 SVD item vectors from the deduped user x item click matrix of events < C4, user = mean of the
event's history item vectors, within-slate AUC on clicked-mixed events >= C4. Six headline stats + distance.
  python fid.py <sim1.npz> [<sim2.npz> ...]"""
import os, sys, json, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
src = open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "mg_r1_fidelity.py")).read().split("R = stats(load('data/train.npz'))")[0]
src = src.replace("sys.path.insert(0, 'tools/loop')", "pass"); exec(src)
import scipy.sparse as sp
from scipy.sparse.linalg import svds
def taste_auc(path):
    T = np.load(path); o = np.argsort(T["r_ev"], kind="stable"); Cc = T["r_item"][o].reshape(-1, 10); Yy = T["r_click"][o].reshape(-1, 10).astype(bool)
    eu = T["e_user"]; ets = T["e_ts"]; ho = T["h_off"]; hi = T["h_item"]; ni = int(max(Cc.max(), hi.max() if len(hi) else 0)) + 1; nu = int(eu.max()) + 1
    pre = ets < C4; cu = np.repeat(eu[pre], 10)[Yy[pre].ravel()]; ci = Cc[pre][Yy[pre]]
    key = np.unique(cu.astype(np.int64) * ni + ci); X = sp.csr_matrix((np.ones(len(key)), (key // ni, key % ni)), shape=(nu, ni))
    _, s, vt = svds(X.astype(float), k=8, random_state=0); V = (vt.T * s); V /= np.linalg.norm(V, axis=1, keepdims=True) + 1e-9
    post = np.flatnonzero((ets >= C4) & Yy.any(1) & ~Yy.all(1)); num = den = 0.0
    for e in post[:: max(1, len(post) // 20000)]:
        h = hi[ho[e]:ho[e + 1]]
        if not len(h): continue
        u = V[h].mean(0); sc = V[Cc[e]] @ u; y = Yy[e]; r = sc.argsort().argsort(); n = y.sum()
        num += r[y].sum() - n * (n - 1) / 2; den += n * (10 - n)
    return num / den
KEYS = ["has_click", "hasclick_by_hlen(0,1-4,5-19,20)", "P(has|prev has)-P(has|prev no)", "item_ctr_excess_var", "repeat_ctr", "taste_auc"]
def head(S, path):
    return {"has_click": float(S["has_click"]), "empty_hist_has": float(S["hasclick_by_hlen(0,1-4,5-19,20)"][0]),
            "persist": float(S["P(has|prev has)-P(has|prev no)"]), "item_xvar": float(S["item_ctr_excess_var"]),
            "repeat_ctr": float(S["repeat_ctr"]), "taste_auc": float(taste_auc(path))}
cache = os.path.join(os.path.dirname(os.path.abspath(__file__)), "real_head.json")
if not os.path.exists(cache):
    R = head(stats(load("data/train.npz")), "data/train.npz"); json.dump(R, open(cache, "w"))
R = json.load(open(cache)); print("REAL", {k: round(v, 5) for k, v in R.items()}, flush=True)
SC = {"has_click": 0.02, "empty_hist_has": 0.05, "persist": 0.02, "item_xvar": 1e-4, "repeat_ctr": 0.05, "taste_auc": 0.02}
for p in sys.argv[1:]:
    H = head(stats(load(p)), p); d = np.sqrt(np.mean([((H[k] - R[k]) / SC[k]) ** 2 for k in R]))
    print(f"{os.path.basename(p)} dist {d:.2f}", {k: round(v, 5) for k, v in H.items()}, flush=True)
