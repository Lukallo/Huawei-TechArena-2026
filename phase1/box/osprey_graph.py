#!/usr/bin/env python3
"""osprey (box6) p5: graph propagation on the SIGNED click / skip user-item graph as a new estimator class (laptop 02:24; Adarsh's
never-run Q50 idea, done training-free in the GF-CF / LightGCN-linear-filter form). Screen on the pool's val rows BEFORE any build.

Graph as of C4 (val cutoff), all pre-cutoff, leak-safe: clicks = histories (warm-up included) + clicked train rows with ts < C4,
deduplicated (as box/box3_g6.py); skips = shown-not-clicked train rows with e_ts < C4. Degree-normalised  Rn = Du^-1/2 R Di^-1/2,
Sn likewise (its own degrees). For a val row (u, i) with the user's normalised click row r_u (and skip row s_u):
  g_cc  = r_u . (Rn^T Rn)[:, i]   users who clicked what u clicked also clicked i   (3-hop, the GF-CF linear filter)
  g_cs  = r_u . (Rn^T Sn)[:, i]   ... and SKIPPED i                                  (signed edge)
  g_sc  = s_u . (Sn^T Rn)[:, i]   users who skipped what u skipped clicked i
  g_ss  = s_u . (Sn^T Sn)[:, i]
  g_sig = z(g_cc) - z(g_cs)        signed combination
  + within-event pct ranks of g_cc / g_sig.
Report per column: within-slate AUC (clicked events, pos-anchored), event-level within Spearman vs combo9, and a cross-fitted
LightGBM residual over combo9 (box3 resmine harness: calibrated init from combo9's rank features, gate folds) for the block.
Bar (laptop): within >= 0.80 alone and rho <= 0.95 vs combo9, else stop; then a family build.
  BASE=../box6_dl/c9v/box2_combo9_va.npy NT=48 python box/osprey_graph.py
"""
import os
import time

import lightgbm as lgb
import numpy as np
import pandas as pd
import scipy.sparse as sp
from scipy.stats import norm
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

t0 = time.time(); C4 = 1737676800; NU, NI = 54456, 50000
say = lambda *a: print(f"[{time.time() - t0:5.0f}s]", *a, flush=True)
T = np.load("data/train.npz"); E = np.load("data/eval.npz"); Z = np.load("adx/pool_rg/pool_r6_rg.npz")
r_ev, r_user, r_item, r_click = T["r_ev"], T["r_user"], T["r_item"], T["r_click"]
e_user, e_ts, h_off, h_item, h_ts = T["e_user"], T["e_ts"], T["h_off"], T["h_item"], T["h_ts"]
y = Z["y_va"].astype(int); vri = Z["va_rowidx"]; ev = r_ev[vri]; vu = r_user[vri].astype(np.int64); vi = r_item[vri].astype(np.int64)
fold = (ev.astype(np.int64) * np.int64(2654435761) % 2**32) % 4
pre = (e_ts < C4)[r_ev]
hu = np.r_[np.repeat(e_user, np.diff(h_off)), np.repeat(E["e_user"], np.diff(E["h_off"]))]
hi = np.r_[h_item, E["h_item"]]; ht = np.r_[h_ts, E["h_ts"]]; hk = ht < C4; ck = pre & (r_click == 1)
cl = pd.DataFrame({"u": np.r_[hu[hk], r_user[ck]], "i": np.r_[hi[hk], r_item[ck]], "t": np.r_[ht[hk], e_ts[r_ev[ck]]]}).drop_duplicates()
sk = pre & (r_click == 0)
assert ht[hk].max() < C4 and e_ts[r_ev[sk]].max() < C4
R = sp.csr_matrix((np.ones(len(cl), np.float32), (cl.u.values.astype(np.int64), cl.i.values.astype(np.int64))), shape=(NU, NI))
S = sp.csr_matrix((np.ones(int(sk.sum()), np.float32), (r_user[sk].astype(np.int64), r_item[sk].astype(np.int64))), shape=(NU, NI))
R.data[:] = 1; R.sum_duplicates(); R.data[:] = 1          # binary click graph (repeat clicks counted once)
S.sum_duplicates(); S.data = np.minimum(S.data, 3).astype(np.float32)   # repeated skips count up to 3
say(f"click edges {R.nnz:,}, skip edges {S.nnz:,}")


def norm_(M):
    du = np.asarray(M.sum(1)).ravel(); di = np.asarray(M.sum(0)).ravel()
    return (sp.diags(1 / np.sqrt(np.maximum(du, 1))) @ M @ sp.diags(1 / np.sqrt(np.maximum(di, 1)))).tocsr().astype(np.float32)


Rn, Sn = norm_(R), norm_(S)
RnT, SnT = Rn.T.tocsr(), Sn.T.tocsr()
# per val row: score = profile_u . (A^T B)[:, i] = (profile_u A^T) . B[:, i]; compute users-at-once in chunks via
# (P_u @ A^T) (users x NU, dense chunk) then @ B (NU x NI) restricted to the rows' candidate items.
ue = vu.reshape(-1, 10)[:, 0]; ie = vi.reshape(-1, 10)
cols = {}


def hop3(Pu_mat, A, B, name, chunk=1500):
    out = np.zeros(len(vu), np.float64)
    BT = B.T.tocsr()                                           # NI x NU: rows = candidate items
    for s in range(0, len(ue), chunk):
        uu = ue[s:s + chunk]
        M = (Pu_mat[uu] @ A.T).toarray()                       # chunk x NU: similarity of u to every user via shared items
        cand = ie[s:s + chunk]                                 # chunk x 10
        Bi = BT[cand.ravel()].tocsr()                          # (chunk*10) x NU sparse
        rep = np.repeat(np.arange(len(uu)), 10)                # row -> its user in the chunk
        nzr = np.repeat(np.arange(Bi.shape[0]), np.diff(Bi.indptr))
        vals = Bi.data.astype(np.float64) * M[rep[nzr], Bi.indices]
        out[s * 10:(s + len(uu)) * 10] = np.bincount(nzr, vals, minlength=Bi.shape[0])
    cols[name] = out
    say(f"{name} done")


hop3(Rn, Rn, Rn, "g_cc"); hop3(Rn, Rn, Sn, "g_cs"); hop3(Sn, Sn, Rn, "g_sc"); hop3(Sn, Sn, Sn, "g_ss")
D = pd.DataFrame(cols); D["e"] = ev
zz = lambda x: (x - x.mean()) / (x.std() + 1e-12)
D["g_sig"] = zz(D.g_cc) - zz(D.g_cs)
D["g_sig2"] = zz(D.g_cc) - zz(D.g_cs) + zz(D.g_sc) - zz(D.g_ss)
for c in ("g_cc", "g_sig", "g_sig2"):
    D[f"{c}_rk"] = D.groupby("e")[c].rank(pct=True)
feat = [c for c in D.columns if c != "e"]


def wauc(s_):
    S_ = np.asarray(s_).reshape(-1, 10); Yv = y.reshape(-1, 10); h = Yv.sum(1) == 1; S_, Yv = S_[h], Yv[h]
    ps = (S_ * Yv).sum(1, keepdims=True); return float(((S_ < ps).sum(1) + 0.5 * ((S_ == ps).sum(1) - 1)).mean() / 9)


BASE = os.environ.get("BASE", "../box6_dl/c9v/box2_combo9_va.npy")
base = pd.Series(np.load(BASE)).rank().values / len(y)


def wrho(a, b):
    df = pd.DataFrame({"e": ev, "a": a, "b": b}); g = df.groupby("e")
    ra, rb = g["a"].rank(), g["b"].rank()
    ra, rb = ra - ra.groupby(df.e).transform("mean"), rb - rb.groupby(df.e).transform("mean")
    num = (ra * rb).groupby(df.e).sum(); den = np.sqrt((ra ** 2).groupby(df.e).sum() * (rb ** 2).groupby(df.e).sum())
    return float((num / den.replace(0, np.nan)).mean())


print(f"combo9 base: within {wauc(base):.4f}, AUC {roc_auc_score(y, base):.5f}")
for c in ("g_cc", "g_cs", "g_sc", "g_ss", "g_sig", "g_sig2"):
    print(f"  {c:7s} within {wauc(D[c].values):.4f}  (neg {wauc(-D[c].values):.4f})  AUC {roc_auc_score(y, D[c].values):.4f}  "
          f"within rho vs combo9 {wrho(D[c].values, base):+.3f}", flush=True)

zb = norm.ppf((pd.Series(base).rank().values - 0.5) / len(base))
ZB = np.c_[zb, zb ** 2, base - pd.Series(base).groupby(ev).transform("max").values, np.log(pd.Series(base).groupby(ev).transform("sum").values)]
fa = lambda s_: np.array([roc_auc_score(y[fold == f], s_[fold == f]) for f in range(4)])


def cv(cs, R_=250):
    P = dict(objective="binary", learning_rate=0.01, num_leaves=7, min_data_in_leaf=2000, feature_fraction=0.8, bagging_fraction=0.8,
             bagging_freq=1, lambda_l2=10, num_threads=int(os.environ.get("NT", 48)), verbose=-1)
    oof = np.zeros(len(y))
    for f in range(4):
        tr, te = fold != f, fold == f; m = LogisticRegression(C=100, max_iter=500).fit(ZB[tr], y[tr])
        a, b = m.decision_function(ZB[tr]), m.decision_function(ZB[te])
        if not cs:
            oof[te] = b; continue
        bst = lgb.train(P, lgb.Dataset(D.loc[tr, cs].values, y[tr], init_score=a), R_)
        oof[te] = b + bst.predict(D.loc[te, cs].values, raw_score=True)
    return oof


o0 = cv([]); a0 = roc_auc_score(y, o0); f0 = fa(o0)
print(f"combo9 calib AUC {a0:.5f}", flush=True)
for name, cs in (("g_cc+rk", ["g_cc", "g_cc_rk"]), ("signed (cc, cs, sig, rk)", ["g_cc", "g_cs", "g_sig", "g_sig_rk"]), ("all graph", feat)):
    for R_ in (250, 500):
        oo = cv(cs, R_)
        print(f"residual over combo9  {name:26s} R{R_}: {roc_auc_score(y, oo) - a0:+.5f} folds {np.round(fa(oo) - f0, 5)}", flush=True)
np.save("box/work/osprey/graph_cols_va.npy", D[feat].values.astype(np.float32)); open("box/work/osprey/graph_names.txt", "w").write("\n".join(feat))
say("OSPREY_GRAPH_DONE")
