#!/usr/bin/env python3
"""CYCLE1 picks 1+2 pre-test: residual over combo6 (box3 resmine/j29 harness, shallow arm).

Base = combo6_va (rank scale; a2-form can be negative), per-fold logistic calibration on [probit rank, square, gap to event
max, log event sum] as init_score; LightGBM residual (lr 0.01, 7 leaves, min_data 2000, L2 10, ff/bf 0.8); folds = hash(ev) % 4.
Exposure cols at C4 via r5b_expo.exposure_feats exactly as box/box4_mixexpo.py (train impressions < C4 + own slate).
Arms:  A  expo control | B  A + J, R, J_rk, J_dmax | C  B + J*ex_cos, J*ex1_17, J*log1p(ui_imp) | RG  A + 16 rg cols
  python -P tools/loop/mg_c1_pretest.py
"""
import os, sys, time
import numpy as np, pandas as pd, lightgbm as lgb
from scipy.stats import norm
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

ROOT = "C:/Users/luka/magpie"; os.chdir(ROOT); sys.path.insert(0, ROOT)
from r5b_expo import exposure_feats

t0 = time.time(); C4 = 1737331200 + 4 * 86400; NI = 50000; NT = int(os.environ.get("NT", 10))
say = lambda *a: print(f"[{time.time()-t0:5.0f}s]", *a, flush=True)
T = np.load("data/train.npz"); Z = np.load("C:/Users/luka/magpie_pool/pool_r6_rg.npz")
r_ev, r_user, r_item, e_ts = T["r_ev"], T["r_user"], T["r_item"], T["e_ts"]
y = Z["y_va"].astype(int); vri = Z["va_rowidx"]; ev = r_ev[vri]; n = len(vri)
fold = (ev.astype(np.int64) * np.int64(2654435761) % 2**32) % 4
L = lambda p: np.load(p, allow_pickle=False)
assert np.array_equal(L("audit_dl/dl1/ex/va_rowidx.npy"), vri)
assert np.array_equal(L("audit_dl/a2p/a2parts/va_rowidx.npy"), vri)
assert (np.diff(ev.reshape(-1, 10), axis=1) == 0).all() and (e_ts[ev] >= C4).all()
c6 = L("audit_dl/dl1/ex/combo6_va.npy").astype(np.float64)
base = pd.Series(c6).rank().values / n
J = L("audit_dl/a2p/a2parts/j14cen_va.npy"); R = L("audit_dl/a2p/a2parts/a1terms_va.npy")
say(f"combo6 AUC {roc_auc_score(y, c6):.5f}; J AUC {roc_auc_score(y, J):.5f} R AUC {roc_auc_score(y, R):.5f}; "
    f"spearman(J, combo6) {pd.Series(J).corr(pd.Series(c6), method='spearman'):.3f}")

# ---- exposure columns (cached)
cp = "work_c1/expo_c4.npz"
if not os.path.exists(cp):
    pre = e_ts[r_ev] < C4; bu, bi = r_user[pre], r_item[pre]
    o = np.lexsort((vri, ev)); rows = vri[o]
    F = exposure_feats(bu, bi, r_user[rows], r_item[rows], np.ones(n, bool))
    inv = np.empty(n, np.int64); inv[o] = np.arange(n)
    keep = ["ex_cos", "ex_cos_dmax", "ex1_17", "ex1_17_dmax", "ex1_17_rk", "ex_unorm", "ex_nimp"]
    X = {k: F[k][inv] for k in keep}
    key = np.unique(bu.astype(np.int64) * NI + bi, return_counts=True)
    k = r_user[vri].astype(np.int64) * NI + r_item[vri]; pos = np.searchsorted(key[0], k)
    hit = (pos < len(key[0])) & (key[0][np.minimum(pos, len(key[0]) - 1)] == k)
    X["ui_imp"] = np.where(hit, key[1][np.minimum(pos, len(key[0]) - 1)], 0).astype(np.float32)
    np.savez(cp, **X); del F
X = dict(np.load(cp))
D = pd.DataFrame({"e": ev}); g = lambda s: pd.Series(s).groupby(ev)
for k_, v in X.items(): D[k_] = v
D["ex_cos_rk"] = g(D.ex_cos.values).rank(pct=True).values
EXPO = ["ex_cos", "ex_cos_dmax", "ex_cos_rk", "ex1_17", "ex1_17_dmax", "ex1_17_rk", "ex_unorm", "ex_nimp"]
D["J"] = J; D["R"] = R; D["J_rk"] = g(J).rank(pct=True).values; D["J_dmax"] = J - g(J).transform("max").values
A2 = ["J", "R", "J_rk", "J_dmax"]
D["Jx_cos"] = J * D.ex_cos; D["Jx_ex117"] = J * D.ex1_17; D["Jx_uimp"] = J * np.log1p(D.ui_imp)
A2X = ["Jx_cos", "Jx_ex117", "Jx_uimp"]

# ---- rg columns (rowid join; mean-fill missing)
rz = np.load("audit_dl/rgc/box1_rgcols_val_c4.npz", allow_pickle=False)
RX = rz["X"]; names = [f"rg_{s}" for s in rz["names"]]; rrid = L("work_c1/rg_rowid.npy"); assert len(rrid) == len(RX)
vrid = L("work_c1/va_rowid.npy")
m = pd.Series(np.arange(len(rrid)), index=rrid).reindex(vrid).values
cov = np.isfinite(m).mean(); idx = np.nan_to_num(m, nan=0).astype(np.int64)
for j, nm in enumerate(names):
    col = RX[idx, j].astype(np.float64); col[~np.isfinite(m)] = np.nan
    D[nm] = np.where(np.isfinite(col), col, np.nanmean(col))
say(f"rg cols {names}; coverage {cov:.5f}; best rg col AUC "
    f"{max(max(roc_auc_score(y, D[c]), 1 - roc_auc_score(y, D[c])) for c in names):.5f}")

# ---- harness
zb = norm.ppf((pd.Series(base).rank().values - 0.5) / n)
ZB = np.c_[zb, zb ** 2, base - g(base).transform("max").values, np.log(g(base).transform("sum").values)]
P = dict(objective="binary", learning_rate=0.01, num_leaves=7, min_data_in_leaf=2000, feature_fraction=0.8,
         bagging_fraction=0.8, bagging_freq=1, lambda_l2=10, num_threads=NT, verbose=-1, seed=0)
RS = (250, 500)
fa = lambda s: np.array([roc_auc_score(y[fold == f], s[fold == f]) for f in range(4)])
Yv = y.reshape(-1, 10); hc = Yv.sum(1) == 1


def wauc(s):
    S = np.asarray(s).reshape(-1, 10)[hc]; Y_ = Yv[hc]; ps = (S * Y_).sum(1, keepdims=True)
    return float(((S < ps).sum(1) + 0.5 * ((S == ps).sum(1) - 1)).mean() / 9)


def cv(cols):
    oof = {r: np.zeros(n) for r in RS}; imp = np.zeros(len(cols))
    for f in range(4):
        tr, te = fold != f, fold == f; lr = LogisticRegression(C=100, max_iter=500).fit(ZB[tr], y[tr])
        a, b = lr.decision_function(ZB[tr]), lr.decision_function(ZB[te])
        if not cols:
            for r in RS: oof[r][te] = b
            continue
        bst = lgb.train(P, lgb.Dataset(D.loc[tr, cols].values, y[tr], init_score=a), max(RS))
        for r in RS: oof[r][te] = b + bst.predict(D.loc[te, cols].values, num_iteration=r, raw_score=True)
        imp += bst.feature_importance("gain")
    return oof, dict(zip(cols, np.round(imp / max(imp.sum(), 1e-9), 3)))


arms = {"cal": [], "A": EXPO, "B": EXPO + A2, "C": EXPO + A2 + A2X, "RG": EXPO + names}
O = {}; I = {}
for k_, cols in arms.items():
    O[k_], I[k_] = cv(cols); say(f"arm {k_} done")
print(f"\nwithin(combo6) {wauc(base):.5f}; global combo6 {roc_auc_score(y, c6):.5f} folds {np.round(fa(c6), 5)}")
for r in RS:
    for k_ in arms:
        s = O[k_][r]; print(f"R{r} {k_:3s} AUC {roc_auc_score(y, s):.5f} folds {np.round(fa(s), 5)} within {wauc(s):.5f}")
    for x, ref in (("A", "cal"), ("B", "A"), ("C", "A"), ("C", "B"), ("RG", "A"), ("B", "cal"), ("C", "cal"), ("RG", "cal")):
        d = roc_auc_score(y, O[x][r]) - roc_auc_score(y, O[ref][r]); df = fa(O[x][r]) - fa(O[ref][r])
        print(f"R{r} {x}-{ref}: global {d:+.5f} folds {np.round(df, 5)} ({(df > 0).sum()}/4) within {wauc(O[x][r]) - wauc(O[ref][r]):+.5f}")
    for x in ("A", "B", "C", "RG"):
        d = roc_auc_score(y, O[x][r]) - roc_auc_score(y, c6); df = fa(O[x][r]) - fa(c6)
        print(f"R{r} {x}-combo6raw: global {d:+.5f} folds {np.round(df, 5)} ({(df > 0).sum()}/4)")
for k_ in ("B", "C", "RG"): print(k_, "gain shares", I[k_])
say("done")
