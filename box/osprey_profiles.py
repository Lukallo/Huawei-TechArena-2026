#!/usr/bin/env python3
"""osprey (box6) p6: user = encoder(clicks + skip set) in two item bases, the cheap screen of the laptop's 02:29 lead (two-tower with
the user built from impressions as well as clicks). Already covered elsewhere: ex_cos (impression profile in the exposure basis),
signed ALS (skips as negative taste), J15 (YASASHWI70: user = mean click vecs + learned multiple of the skip mean). This screens the
crossed views those don't have, in fixed bases from box/box3_g6.py (exec'd unchanged up to its bases): Qn = L1 taste item vectors
at C4 (unit, K16), Fi = exposure-SVD item vectors (unit, K24). All pre-C4 (clicks deduped as box3_g6; skips = shown-not-clicked).
Per val row (u, i), for B in (Qn, Fi):
  {B}_c  = cos(B_i, mean B[clicked by u])          click profile
  {B}_s  = cos(B_i, mean B[skipped by u])          skip profile
  {B}_cs = {B}_c - {B}_s                            contrast (clicked minus merely shown)
  + within-event pct ranks of the contrasts.
Report within-slate AUC, rho vs combo9 and the residual over combo9 (box3 resmine harness).
  BASE=../box6_dl/c9v/box2_combo9_va.npy NT=48 python box/osprey_profiles.py
"""
import os
import sys

root = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); os.chdir(root); sys.path.insert(0, root)
src = open("box/box3_g6.py").read()
pre = src[:src.index('say("bases ready")')] + 'say("bases ready")\n'
G = {"__name__": "box3_g6_prefix"}
exec(compile(pre, "box3_g6.py[bases]", "exec"), G)
globals().update({k: v for k, v in G.items() if not k.startswith("__")})

import lightgbm as lgb  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import scipy.sparse as sp  # noqa: E402
from scipy.stats import norm  # noqa: E402
from sklearn.linear_model import LogisticRegression  # noqa: E402
from sklearn.metrics import roc_auc_score  # noqa: E402

sk = pre & (r_click == 0)
su, si = r_user[sk].astype(np.int64), r_item[sk].astype(np.int64)
assert e_ts[r_ev[sk]].max() < C4
Rc = sp.csr_matrix((np.ones(len(cu_), np.float32), (cu_, ci_)), shape=(NU, NI)); Rc.sum_duplicates(); Rc.data[:] = 1
Rs = sp.csr_matrix((np.ones(len(su), np.float32), (su, si)), shape=(NU, NI)); Rs.sum_duplicates(); Rs.data[:] = 1
D = pd.DataFrame({"e": ev})
unit = lambda X: X / (np.linalg.norm(X, axis=1, keepdims=True) + 1e-9)
for tag, B in (("ta", Qn.astype(np.float32)), ("ex", Fi.astype(np.float32))):
    Pc = unit(np.asarray(Rc @ B)); Ps = unit(np.asarray(Rs @ B)); Bi = B[vi]
    D[f"{tag}_c"] = (Bi * Pc[vu]).sum(1); D[f"{tag}_s"] = (Bi * Ps[vu]).sum(1)
    D[f"{tag}_cs"] = D[f"{tag}_c"] - D[f"{tag}_s"]
    D[f"{tag}_cs_rk"] = D.groupby("e")[f"{tag}_cs"].rank(pct=True)
    say(f"{tag}: users with clicks {(np.asarray(Rc.sum(1)).ravel() > 0).mean():.3f}, with skips {(np.asarray(Rs.sum(1)).ravel() > 0).mean():.3f}")
feat = [c for c in D.columns if c != "e"]


def wauc(s_):
    S_ = np.asarray(s_).reshape(-1, 10); Yv = y.reshape(-1, 10); h = Yv.sum(1) == 1; S_, Yv = S_[h], Yv[h]
    ps = (S_ * Yv).sum(1, keepdims=True); return float(((S_ < ps).sum(1) + 0.5 * ((S_ == ps).sum(1) - 1)).mean() / 9)


def wrho(a, b):
    df = pd.DataFrame({"e": ev, "a": a, "b": b}); g = df.groupby("e")
    ra, rb = g["a"].rank(), g["b"].rank()
    ra, rb = ra - ra.groupby(df.e).transform("mean"), rb - rb.groupby(df.e).transform("mean")
    num = (ra * rb).groupby(df.e).sum(); den = np.sqrt((ra ** 2).groupby(df.e).sum() * (rb ** 2).groupby(df.e).sum())
    return float((num / den.replace(0, np.nan)).mean())


base = pd.Series(np.load(os.environ.get("BASE", "../box6_dl/c9v/box2_combo9_va.npy"))).rank().values / len(y)
print(f"combo9 base: within {wauc(base):.4f}")
for c in ("ta_c", "ta_s", "ta_cs", "ex_c", "ex_s", "ex_cs"):
    print(f"  {c:6s} within {wauc(D[c].values):.4f}  AUC {roc_auc_score(y, D[c].values):.4f}  within rho vs combo9 {wrho(D[c].values, base):+.3f}", flush=True)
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
for name, cs in (("taste-space skip profile", ["ta_s", "ta_cs", "ta_cs_rk"]), ("exposure-space click profile", ["ex_c", "ex_cs", "ex_cs_rk"]),
                 ("all profile cols", feat)):
    for R_ in (250, 500):
        oo = cv(cs, R_)
        print(f"residual over combo9  {name:30s} R{R_}: {roc_auc_score(y, oo) - a0:+.5f} folds {np.round(fa(oo) - f0, 5)}", flush=True)
say("OSPREY_PROFILES_DONE")
