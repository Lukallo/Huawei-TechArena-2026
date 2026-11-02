#!/usr/bin/env python3
"""G5 group click-share columns (box3 pre-test batch 7, +0.00018..+0.00028 4/4 as a residual over the kept blend).

g5_cols(cut, tgt_u, tgt_i, tgt_ev, train, evalz=None, K=20, seed=0) -> dict of float32 columns aligned with the target rows.
Leak-safe as of `cut`: groups = k-means (K) on dims 1-19 of the rank-24 exposure SVD (r5b_expo recipe: row/col^0.5-normalised
impressions with event time < cut, plus the targets' own slates), fitted on the 8,000 most-shown items; user click shares from
all clicks with time < cut (train clicked rows + history entries of train AND eval events, deduped on (user, item, ts)).
Columns: g5_clk (smoothed click share of the candidate's group), g_nclk (user's clicks in it), g5_imp (impression share),
g5_def (imp - clk), and within-event rank / gap-to-max of g5_clk and g5_def. Target rows must come in events of 10.
  python box/box3_g5.py      # self-check: rebuild the VAL_DAY=4 pool-row columns
"""
import numpy as np
import pandas as pd
import scipy.sparse as sp
from scipy.sparse.linalg import svds
from sklearn.cluster import KMeans

NU, NI = 54456, 50000


def g5_cols(cut, tgt_u, tgt_i, tgt_ev, train, evalz=None, K=20, seed=0):
    r_ev, r_user, r_item, r_click = train["r_ev"], train["r_user"], train["r_item"], train["r_click"]
    e_ts = train["e_ts"]
    tgt_u = np.asarray(tgt_u, np.int64); tgt_i = np.asarray(tgt_i, np.int64)
    pre = (e_ts < cut)[r_ev]
    bu, bi = r_user[pre].astype(np.int64), r_item[pre].astype(np.int64)
    key = np.unique(np.r_[bu * NI + bi, tgt_u * NI + tgt_i]); Lu, Li = key // NI, key % NI
    M = sp.csr_matrix((np.ones(len(Lu), np.float32), (Lu, Li)), shape=(NU, NI))
    r = np.asarray(M.sum(1)).ravel(); cc = np.asarray(M.sum(0)).ravel()
    Mn = sp.diags(1 / np.maximum(r, 1) ** 0.5) @ M @ sp.diags(1 / np.maximum(cc, 1) ** 0.5)
    _, s, Vt = svds(Mn.astype(np.float64), k=24, random_state=0); o = np.argsort(-s)
    Fi = Vt[o].T * np.sqrt(s[o]); Fi = Fi / (np.linalg.norm(Fi, axis=1, keepdims=True) + 1e-9)
    top = np.argsort(-np.bincount(bi, minlength=NI))[:8000]
    grp = KMeans(K, n_init=4, random_state=seed).fit(Fi[top, 1:20]).predict(Fi[:, 1:20])
    hus, his, hts = [], [], []
    for z in [train] + ([evalz] if evalz is not None else []):
        hus.append(np.repeat(z["e_user"], np.diff(z["h_off"]))); his.append(z["h_item"]); hts.append(z["h_ts"])
    hu, hi, ht = np.concatenate(hus), np.concatenate(his), np.concatenate(hts); hk = ht < cut
    ck = pre & (r_click == 1)
    cl = pd.DataFrame({"u": np.r_[hu[hk], r_user[ck]], "i": np.r_[hi[hk], r_item[ck]],
                       "t": np.r_[ht[hk], e_ts[r_ev[ck]]]}).drop_duplicates()
    q = tgt_u * K + grp[tgt_i]
    n_imp_ug = pd.Series(1, index=bu * K + grp[bi]).groupby(level=0).size()
    n_imp_u = np.bincount(bu, minlength=NU).astype(float)
    n_clk_ug = pd.Series(1, index=cl.u.values.astype(np.int64) * K + grp[cl.i.values]).groupby(level=0).size()
    n_clk_u = np.bincount(cl.u.values, minlength=NU).astype(float)
    F = {}
    F["g5_imp"] = n_imp_ug.reindex(q).fillna(0).values / np.maximum(n_imp_u[tgt_u], 1)
    F["g_nclk"] = n_clk_ug.reindex(q).fillna(0).values
    F["g5_clk"] = (F["g_nclk"] + 0.05 * 2) / (n_clk_u[tgt_u] + 2)
    F["g5_def"] = F["g5_imp"] - F["g5_clk"]
    D = pd.DataFrame({"e": np.asarray(tgt_ev), **F}); gb = D.groupby("e")
    for c in ["g5_clk", "g5_def"]:
        F[f"{c}_rk"] = gb[c].rank(pct=True).values; F[f"{c}_dmax"] = (D[c] - gb[c].transform("max")).values
    return {k: np.asarray(v, np.float32) for k, v in F.items()}


if __name__ == "__main__":
    T = np.load("data/train.npz"); E = np.load("data/eval.npz"); Z = np.load("adx/pool_rg/pool_r6_rg.npz")
    vri = Z["va_rowidx"]
    F = g5_cols(1737676800, T["r_user"][vri], T["r_item"][vri], T["r_ev"][vri], T, E)
    y = Z["y_va"].astype(int).reshape(-1, 10); h = y.sum(1) == 1
    S = F["g5_clk"].reshape(-1, 10)[h]; ps = (S * y[h]).sum(1, keepdims=True)
    print("self-check g5_clk within", round(float(((S < ps).sum(1) + 0.5 * ((S == ps).sum(1) - 1)).mean() / 9), 4), "(pre-test 0.5739)")
