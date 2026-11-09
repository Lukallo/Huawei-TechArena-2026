#!/usr/bin/env python3
"""box3: three laptop pre-tests (2 Nov).
A  repeat-masked L1: how many positive L1 cells would masking repeat clicks remove? (cells are unique (user,item) pairs)
B  G4 group satiation (hours since the user's last click on the candidate's exposure group; group clicks in last 24/72 h)
   + G5 group deficit (user's pre-C4 impression share of the group minus click share), Q23 groups (k-means K=20 on the
   exposure basis dims 1-19, fitted on the 8,000 most-shown items), as a cross-fitted residual over the kept blend.
C  click-model shape: click rate vs L1 taste cos (partialled on exposure) in 30 quantile bins, clicked val events.
"""
import os
import time

import lightgbm as lgb
import numpy as np
import pandas as pd
import scipy.sparse as sp
from scipy.sparse.linalg import svds
from scipy.stats import norm
from sklearn.cluster import KMeans
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

t0 = time.time(); C4 = 1737676800; NU, NI = 54456, 50000
KG = int(os.environ.get("KG", 20)); SEED = int(os.environ.get("SEED", 0)); ARMSET = os.environ.get("ARMSET", "main")
T = np.load("data/train.npz"); E = np.load("data/eval.npz"); Z = np.load("adx/pool_rg/pool_r6_rg.npz")
r_ev, r_user, r_item, r_click = T["r_ev"], T["r_user"], T["r_item"], T["r_click"]
e_user, e_ts, h_off, h_item, h_ts = T["e_user"], T["e_ts"], T["h_off"], T["h_item"], T["h_ts"]
y = Z["y_va"].astype(int); vri = Z["va_rowidx"]; ev = r_ev[vri]; vu = r_user[vri].astype(np.int64); vi = r_item[vri].astype(np.int64)
fold = (ev.astype(np.int64) * np.int64(2654435761) % 2**32) % 4

# ---------------- A
hu = np.repeat(e_user, np.diff(h_off)); hk = h_ts < C4
pre = (e_ts < C4)[r_ev]
clk_rows = pre & (r_click == 1)
allc = pd.DataFrame({"u": np.r_[hu[hk], r_user[clk_rows]], "i": np.r_[h_item[hk], r_item[clk_rows]],
                     "t": np.r_[h_ts[hk], e_ts[r_ev[clk_rows]]]}).drop_duplicates()
n_click_events = len(allc); n_cells = len(allc.drop_duplicates(["u", "i"]))
print(f"A: unique (user,item,ts) clicks before C4 {n_click_events}, unique (user,item) cells {n_cells}; repeat clicks "
      f"{n_click_events - n_cells} ({(n_click_events - n_cells) / n_click_events:.1%}). L1/L14 positives = unique cells, so a "
      f"repeat mask removes 0 cells (each pair keeps its first click).", flush=True)

# ---------------- groups (Q23 recipe)
bu, bi = r_user[pre].astype(np.int64), r_item[pre].astype(np.int64)
key = np.unique(np.r_[bu * NI + bi, vu * NI + vi]); Lu, Li = key // NI, key % NI
M = sp.csr_matrix((np.ones(len(Lu), np.float32), (Lu, Li)), shape=(NU, NI))
r = np.asarray(M.sum(1)).ravel(); cc = np.asarray(M.sum(0)).ravel()
Mn = sp.diags(1 / np.maximum(r, 1) ** 0.5) @ M @ sp.diags(1 / np.maximum(cc, 1) ** 0.5)
_, s, Vt = svds(Mn.astype(np.float64), k=24, random_state=0); o = np.argsort(-s)
Fi = Vt[o].T * np.sqrt(s[o]); Fi = Fi / (np.linalg.norm(Fi, axis=1, keepdims=True) + 1e-9)
imp_i = np.bincount(bi, minlength=NI); top = np.argsort(-imp_i)[:8000]
km = KMeans(KG, n_init=4, random_state=SEED).fit(Fi[top, 1:20]); grp = km.predict(Fi[:, 1:20])
print(f"groups: sizes {np.bincount(grp, minlength=KG).min()}..{np.bincount(grp, minlength=KG).max()} [{time.time()-t0:.0f}s]", flush=True)

# ---------------- B features
et = e_ts[ev].astype(np.int64); g_c = grp[vi]
cl = allc.assign(g=grp[allc.i.values]).sort_values("t")
# per (user, group): sorted click times
ug = cl.u.values.astype(np.int64) * KG + cl.g.values
order = np.lexsort((cl.t.values, ug)); ug_s, t_s = ug[order], cl.t.values[order]
q = vu * KG + g_c
lo = np.searchsorted(ug_s, q, "left"); hi = np.searchsorted(ug_s, q, "right")
# clicks are all < C4 <= event time, so every click of the pair counts as "before the event"
last = np.where(hi > lo, t_s[np.maximum(hi - 1, 0)], -1)
D = pd.DataFrame({"e": ev})
D["g4_hrs"] = np.where(last > 0, (et - last) / 3600, 9999.0)
for w in (24, 72):
    cut = np.searchsorted(ug_s * 0 + 0, 0)  # placeholder to keep shapes clear
    # count of the pair's clicks with t >= et - w h, via searchsorted on the composite key (ug, t)
    comp = ug_s.astype(np.float64) * 1e10 + t_s
    D[f"g4_n{w}"] = (np.searchsorted(comp, q * 1e10 + et, "left") - np.searchsorted(comp, q * 1e10 + (et - w * 3600), "left"))
n_imp_ug = pd.Series(1, index=bu * KG + grp[bi]).groupby(level=0).size()
n_imp_u = np.bincount(bu, minlength=NU).astype(float)
n_clk_ug = pd.Series(1, index=cl.u.values.astype(np.int64) * KG + cl.g.values).groupby(level=0).size()
n_clk_u = np.bincount(cl.u.values, minlength=NU).astype(float)
imp_sh = n_imp_ug.reindex(q).fillna(0).values / np.maximum(n_imp_u[vu], 1)
clk_sh = (n_clk_ug.reindex(q).fillna(0).values + 0.05 * 2) / (n_clk_u[vu] + 2)
D["g5_def"] = imp_sh - clk_sh; D["g5_imp"] = imp_sh; D["g5_clk"] = clk_sh; D["g_nclk"] = n_clk_ug.reindex(q).fillna(0).values
gb = D.groupby("e")
for c in ["g4_hrs", "g5_def", "g5_clk"]:
    D[f"{c}_rk"] = gb[c].rank(pct=True); D[f"{c}_dmax"] = D[c] - gb[c].transform("max")


def wauc(s_):
    S = np.asarray(s_).reshape(-1, 10); Yv = y.reshape(-1, 10); h = Yv.sum(1) == 1; S, Yv = S[h], Yv[h]
    ps = (S * Yv).sum(1, keepdims=True); return float(((S < ps).sum(1) + 0.5 * ((S == ps).sum(1) - 1)).mean() / 9)


for c in ["g4_hrs", "g4_n24", "g4_n72", "g5_def", "g5_imp", "g5_clk"]:
    print(f"B standalone {c:7s} within {wauc(-D[c].values if c == 'g4_hrs' else D[c].values):.4f}")
base = np.load("box/work/box3/base_kept_va.npy")
zb = norm.ppf((pd.Series(base).rank().values - 0.5) / len(base))
ZB = np.c_[zb, zb ** 2, base - pd.Series(base).groupby(ev).transform("max").values, np.log(pd.Series(base).groupby(ev).transform("sum").values)]
fa = lambda s_: np.array([roc_auc_score(y[fold == f], s_[fold == f]) for f in range(4)])


def cv(cols, R, leaves=31, minleaf=400):
    P = dict(objective="binary", learning_rate=0.01, num_leaves=leaves, min_data_in_leaf=minleaf, feature_fraction=0.8,
             bagging_fraction=0.8, bagging_freq=1, lambda_l2=10, num_threads=90, verbose=-1)
    oof = np.zeros(len(y))
    for f in range(4):
        tr, te = fold != f, fold == f; m = LogisticRegression(C=100, max_iter=500).fit(ZB[tr], y[tr])
        a, b = m.decision_function(ZB[tr]), m.decision_function(ZB[te])
        if not cols:
            oof[te] = b; continue
        bst = lgb.train(P, lgb.Dataset(D.loc[tr, cols].values, y[tr], init_score=a), R); oof[te] = b + bst.predict(D.loc[te, cols].values, raw_score=True)
    return oof


o0 = cv([], 0); a0 = roc_auc_score(y, o0); f0 = fa(o0)
G4 = ["g4_hrs", "g4_n24", "g4_n72", "g4_hrs_rk", "g4_hrs_dmax"]; G5 = ["g5_def", "g5_imp", "g5_clk", "g_nclk", "g5_def_rk", "g5_def_dmax", "g5_clk_rk", "g5_clk_dmax"]
SH = dict(leaves=7, minleaf=2000)
ARMS = {"main": [("G4", G4, {}), ("G5", G5, {}), ("G4+G5", G4 + G5, {}), ("G4+G5 shallow", G4 + G5, SH)],
        "ablate": [("G5 shallow", G5, SH), ("clk only", ["g5_clk", "g5_clk_rk", "g5_clk_dmax", "g_nclk"], SH),
                   ("imp only", ["g5_imp"], SH), ("def only", ["g5_def", "g5_def_rk", "g5_def_dmax"], SH)],
        "g5": [("G5 shallow", G5, SH)]}[ARMSET]
for name, cols, kw in ARMS:
    oo = cv(cols, 250, **kw)
    print(f"B residual {name:14s} vs calib {roc_auc_score(y, oo) - a0:+.5f} folds {np.round(fa(oo) - f0, 5)}", flush=True)

if ARMSET != "main":
    raise SystemExit
# ---------------- C
L = np.load("box/work/box3/eo_0.npz"); cos, ex = L["cos"].astype(float), L["ex"].astype(float)
Yv = y.reshape(-1, 10); h = np.repeat(Yv.sum(1) == 1, 10)
cs, exs, yy = cos[h], ex[h], y[h]
res = cs - np.polyval(np.polyfit(exs, cs, 1), exs)
for name, sc in [("L1 cos raw", cs), ("L1 cos | exposure", res)]:
    qb = pd.qcut(sc, 30, labels=False, duplicates="drop"); df = pd.DataFrame({"q": qb, "s": sc, "y": yy}).groupby("q").agg(s=("s", "mean"), r=("y", "mean"))
    lg = np.log(df.r / (1 - df.r)); sl = np.diff(lg) / np.diff(df.s)
    print(f"C {name}: rate {df.r.iloc[0]:.3f} -> {df.r.iloc[-1]:.3f}; local logit slope by bin (10 groups of 3): "
          f"{np.round([sl[i:i+3].mean() for i in range(0, len(sl), 3)], 1)}")
    print("   bins (score, rate): " + " ".join(f"({a:.2f},{b:.3f})" for a, b in zip(df.s.values[::3], df.r.values[::3])))
    # logistic vs steep-step fits on the 30 bins (binomial log-lik of the row-level data)
    lr = LogisticRegression(C=1e6).fit(sc[:, None], yy); pl = lr.predict_proba(sc[:, None])[:, 1]
    best = None
    for thr in np.quantile(sc, np.linspace(0.05, 0.95, 37)):
        st = (sc > thr).astype(float); lo_, hi_ = yy[st == 0].mean(), yy[st == 1].mean(); ps = np.where(st == 1, hi_, lo_)
        ll = np.sum(yy * np.log(ps) + (1 - yy) * np.log(1 - ps)); best = ll if best is None or ll > best else best
    lll = np.sum(yy * np.log(pl) + (1 - yy) * np.log(1 - pl))
    print(f"   loglik logistic {lll:.0f} (slope {lr.coef_[0][0]:.2f}) vs best single step {best:.0f}")
print(f"done [{time.time()-t0:.0f}s]")
