#!/usr/bin/env python3
"""fm-discoverer D2d (1 Nov night): per-click features for the h 1-4 cohort (estimator efficiency at low k).
Production families see the history through aggregates (mean / max similarity, counts). With k <= 4 clicks the
individual clicks can be given to a model one by one: for each history slot j (most recent first) the co-click PMI of
that history item with the candidate, that item's click count (vector reliability), and the age of the click.
 (a) blend within AUC by EXACT h_len 0..20 (is k = 1..4 on a smooth information curve or below it?) and by u_imp bin;
 (b) co-click PMI from the pre-C4 click log (histories with h_ts < C4 + train clicks < C4, train.npz only, deduped
     (user, item)): within AUC on h 1-4 events of max_j / mean_j / most-recent PMI vs the blend's 0.7377;
 (c) residual over probit(rank(blend)) on the cohort rows only (other rows unchanged): LightGBM (init_score) with the
     per-click columns, 4 user folds, global held-out delta on ALL pool rows; same with a logistic 3-column residual;
     noise control = the same LightGBM on permuted columns.
Leak: the click log is strictly pre-C4; val labels only score. < 2 GB, ~5 min.
"""
import sys, time
import os as _os; _FMR = _os.environ.get("FM_ROOT") or _os.path.abspath(_os.path.join(_os.path.dirname(_os.path.abspath(__file__)), "../../..")); _FMP = _os.environ.get("FM_POOL_DIR") or _os.path.abspath(_os.path.join(_FMR, "..", "fm_pool"))  # portable paths: FM_ROOT, FM_POOL_DIR
sys.path.insert(0, (_FMR + ""))
import numpy as np, scipy.sparse as sp
from scipy.stats import norm
from sklearn.metrics import roc_auc_score as AUC
from sklearn.linear_model import LogisticRegression
import lightgbm as lgb
from fm_cohorts import load_pool, val_cohorts, within_auc, T0, DAY

t0 = time.time()
_z = np.load((_FMR + "/data/train.npz"))
T = {k: _z[k] for k in ("r_ev", "r_user", "r_item", "r_click", "e_user", "e_ts", "h_off", "h_item", "h_ts")}
y, ri, blend, rg = load_pool(); n = len(y); E = n // 10
C4 = T0 + 4 * DAY
coh, cv = val_cohorts(T, ri)
base = AUC(y, blend)
pb = norm.ppf(np.clip(blend, 1e-6, 1 - 1e-6))
hl_e = cv["hl"].reshape(E, 10)[:, 0]; ui_e = cv["uimp"].reshape(E, 10)[:, 0]
ev_idx = T["r_ev"][ri].reshape(E, 10)[:, 0]
print(f"blend global {base:.5f} within {within_auc(blend, y):.5f} [{time.time()-t0:.0f}s]")

print("\n(a) blend within AUC by exact h_len (val events, n):")
print("    " + " ".join(f"h{k}:{within_auc(blend, y, np.repeat(hl_e == k, 10)):.3f}({(hl_e==k).sum()})" for k in range(21)))
for lo, hi in [(0, 0), (1, 20), (21, 60), (61, 10**9)]:
    m = (ui_e >= lo) & (ui_e <= hi)
    print(f"    u_imp {lo}-{hi}: " + " ".join(f"h{k}:{within_auc(blend, y, np.repeat(m & (hl_e == k), 10)):.3f}" for k in range(0, 10)))

# ---------------- pre-C4 click log -> co-click counts
NU = int(T["e_user"].max()) + 1; NI = int(max(T["r_item"].max(), T["h_item"].max())) + 1
ev_of_h = np.repeat(np.arange(len(T["e_user"])), np.diff(T["h_off"]))
mh = T["h_ts"] < C4
pu = np.concatenate([T["e_user"][ev_of_h[mh]], T["r_user"][(T["r_click"] == 1) & (T["e_ts"][T["r_ev"]] < C4)]])
pi = np.concatenate([T["h_item"][mh], T["r_item"][(T["r_click"] == 1) & (T["e_ts"][T["r_ev"]] < C4)]])
H = sp.csr_matrix((np.ones(len(pu), np.float32), (pu, pi)), shape=(NU, NI)); H.data[:] = 1.0; H.sum_duplicates(); H.data[:] = 1.0
cu = np.asarray(H.sum(1)).ravel(); ci = np.asarray(H.sum(0)).ravel()
print(f"\n(b) click log: {H.nnz} (user, item) pairs, {int((cu > 0).sum())} users, {int((ci > 0).sum())} items [{time.time()-t0:.0f}s]")
C = (H.T @ H).tocsr(); C.setdiag(0); C.eliminate_zeros()
print(f"    co-click matrix nnz {C.nnz} [{time.time()-t0:.0f}s]")
Ntot = cu.sum()
# cohort rows: h 1-4
mrow = coh["h1_4"]; rows = np.where(mrow)[0]; ev_c = np.unique(ev_idx[hl_e.__ge__(1) & hl_e.__le__(4)])
ecoh = np.where((hl_e >= 1) & (hl_e <= 4))[0]       # pool event indices in the cohort
K = 4
feat = np.full((len(ecoh) * 10, 3 * K + 4), np.nan, np.float32)
for a, e in enumerate(ecoh):
    ev = ev_idx[e]; h0, h1 = T["h_off"][ev], T["h_off"][ev + 1]
    items_h = T["h_item"][h0:h1][::-1]; ts_h = T["h_ts"][h0:h1][::-1]   # most recent first
    cand = T["r_item"][ri[e * 10:(e + 1) * 10]]
    for j, (A, ta) in enumerate(zip(items_h[:K], ts_h[:K])):
        cab = np.asarray(C[A, cand].todense()).ravel()
        pmi = np.log((cab + 0.5) * Ntot / ((ci[A] + 1) * (ci[cand] + 1)))
        feat[a * 10:(a + 1) * 10, j] = pmi
        feat[a * 10:(a + 1) * 10, K + j] = np.log1p(ci[A])
        feat[a * 10:(a + 1) * 10, 2 * K + j] = np.log1p((C4 - ta) / 3600.0)
    blk = feat[a * 10:(a + 1) * 10, :K]
    feat[a * 10:(a + 1) * 10, 3 * K] = np.nanmax(blk, 1); feat[a * 10:(a + 1) * 10, 3 * K + 1] = np.nanmean(blk, 1)
    feat[a * 10:(a + 1) * 10, 3 * K + 2] = np.log1p(ci[cand]); feat[a * 10:(a + 1) * 10, 3 * K + 3] = h1 - h0
names = [f"pmi{j}" for j in range(K)] + [f"logc_h{j}" for j in range(K)] + [f"age_h{j}" for j in range(K)] + ["pmi_max", "pmi_mean", "logc_cand", "h_len"]
rows = np.concatenate([np.arange(e * 10, (e + 1) * 10) for e in ecoh]); yc = y[rows]; pbc = pb[rows]
print(f"    cohort rows {len(rows)} events {len(ecoh)} [{time.time()-t0:.0f}s]")
mc = np.zeros(n, bool); mc[rows] = True
for nm, col in (("pmi most recent", 0), ("pmi_max", 3 * K), ("pmi_mean", 3 * K + 1), ("logc_cand", 3 * K + 2)):
    s = np.full(n, 0.0); s[rows] = np.nan_to_num(feat[:, col], nan=-20)
    print(f"    within AUC on h 1-4: {nm:16s} {within_auc(s, y, mc):.4f}   (blend {within_auc(blend, y, mc):.4f})")
# centred within event, as a direct correlation with the blend's within part
pbw = (pbc.reshape(-1, 10) - pbc.reshape(-1, 10).mean(1, keepdims=True)).ravel()
fw = np.nan_to_num(feat[:, 3 * K], nan=-20).reshape(-1, 10); fw = (fw - fw.mean(1, keepdims=True)).ravel()
print(f"    corr(within-centred pmi_max, within-centred probit blend) on cohort rows {np.corrcoef(fw, pbw)[0,1]:.3f}")

# ---------------- (c) residual gates, 4 user folds, global delta on all pool rows
users_c = T["e_user"][ev_idx[ecoh]]; rng = np.random.default_rng(0)
uf = rng.integers(0, 4, NU)[users_c]; fold_row = np.repeat(uf, 10)
Xf = np.nan_to_num(feat, nan=-20.0)


def gate(make_pred, name):
    deltas = []
    for f in range(4):
        tr = fold_row != f; te = fold_row == f
        z = make_pred(tr, te)
        # held-out fold's events: compare cand vs base on all pool rows whose event is NOT in the cohort's train folds
        # (global AUC over all rows, cohort train-fold rows kept at the blend to avoid in-sample optimism)
        s = pb.copy(); s[rows[te]] += z
        keep = np.ones(n, bool); keep[rows[tr]] = False
        deltas.append(AUC(y[keep], s[keep]) - AUC(y[keep], pb[keep]))
    d = np.array(deltas)
    print(f"  {name:36s} held-out {d.mean():+.5f} folds {np.round(d, 5).tolist()} ({(d > 0).sum()}/4 > 0)")
    return d.mean()


P = dict(objective="binary", learning_rate=0.03, num_leaves=15, min_data_in_leaf=300, feature_fraction=0.8,
         bagging_fraction=0.8, bagging_freq=1, lambda_l2=10.0, verbose=-1, num_threads=4, seed=0)


def lgb_pred(X):
    def f(tr, te):
        d = lgb.Dataset(X[tr], yc[tr], init_score=pbc[tr])
        b = lgb.train(P, d, num_boost_round=300)
        return b.predict(X[te], raw_score=True)
    return f


def logit_pred(X):
    def f(tr, te):
        mu, sd = X[tr].mean(0), X[tr].std(0) + 1e-9; Xs = (X - mu) / sd
        lr = LogisticRegression(C=0.3, max_iter=2000).fit(np.hstack([pbc[tr, None], Xs[tr]]), yc[tr])
        return Xs[te] @ lr.coef_[0, 1:]
    return f


print("\n(c) residual over probit(rank(blend)) on h 1-4 rows (global held-out delta, all pool rows)")
gate(lgb_pred(Xf), "LightGBM per-click (16 cols)")
gate(lgb_pred(Xf[:, 3 * K:]), "LightGBM aggregates only (4 cols)")
gate(logit_pred(Xf[:, [0, 3 * K, 3 * K + 1]]), "logistic pmi recent/max/mean")
perm = rng.permutation(len(rows)); gate(lgb_pred(Xf[perm]), "noise control (rows permuted)")
print(f"done [{time.time()-t0:.0f}s]")
