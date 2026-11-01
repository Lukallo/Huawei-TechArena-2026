"""Discoverer round 12, part A: where the board AUC lives for the current blend (r6_b), and post-hoc cross-event
recalibration of the blend, cross-fitted by event on VAL_DAY=4 (47,909 events shared with Luka's split).

  A1 decomposition: global, event AUC of S_e (has-click), share-only, oracle-any x share
  A2 recalibrations (2-fold by event, 3 repeats):
     iso  : q = isotonic(rank) globally (no AUC change), P(any) <- isotonic(S_e), q' = q * P/S
     gbm  : P(any) <- small LightGBM on event stats of the blend + context (delay, u_imp, h_len, ...)
     temp : score = a*log S_e + T*log share (2-param grid)
     row  : small LightGBM on [logit q, log share, log S, rank in event, max share, context] (row level)
Light: < 1 GB.
"""
import numpy as np
from scipy.stats import rankdata
from sklearn.isotonic import IsotonicRegression
from sklearn.metrics import roc_auc_score
import lightgbm as lgb

D = "data"
mR = np.load(f"{D}/ovn_Rva.npy"); sR = np.load(f"{D}/luka_v94/data/s4_Rva.npy")
keep = np.isin(mR, sR)
y = np.load(f"{D}/ovn_yva.npy")[keep].astype(np.int8)
n = len(y); E = n // 10
cols = open(f"{D}/ovn_cols.txt").read().split()
X = np.load(f"{D}/ovn_Xva.npy", mmap_mode="r")
ctx_names = ["hrs_since_cut", "u_imp", "u_ctr", "h_len", "h_since_last_h", "u_since_last_imp_h", "u_noclick_util",
             "postU_pany", "postJ_pany", "h_n_1d"]
ctx = np.stack([np.asarray(X[:, cols.index(c)])[keep] for c in ctx_names], 1).astype(np.float32)
ctx_e = ctx.reshape(E, 10, -1)[:, 0, :]

p = np.load(f"{D}/r6_b_va.npy"); assert len(p) == n
ye = y.reshape(E, 10).max(1)
print(f"rows {n} events {E} click rate {y.mean():.4f} has-click {ye.mean():.4f}")
print(f"global r6_b {roc_auc_score(y, p):.5f}")

rng = np.random.default_rng(0)


def stats(q):
    Q = q.reshape(E, 10); S = Q.sum(1); sh = Q / S[:, None]
    return Q, S, sh


def ev_feats(Q, S, sh):
    srt = -np.sort(-sh, 1)
    ent = -(sh * np.log(sh + 1e-12)).sum(1)
    return np.column_stack([np.log(S), srt[:, 0], srt[:, 1], srt[:, 0] - srt[:, 1], ent, np.log(Q.max(1)), ctx_e])


res = {k: [] for k in ["base", "share", "oracle_any", "iso", "gbm", "temp", "row", "gbm_ctxonly"]}
for rep in range(3):
    fold = rng.integers(0, 2, E)
    fr = np.repeat(fold, 10)
    out = {k: np.zeros(n) for k in res if k not in ("base", "share", "oracle_any")}
    for f in (0, 1):
        tr, te = fr != f, fr == f
        etr, ete = fold != f, fold == f
        iso = IsotonicRegression(out_of_bounds="clip", y_min=1e-5, y_max=0.999).fit(p[tr], y[tr])
        q = np.clip(iso.predict(p), 1e-5, None) + 1e-7 * p      # tie-break by rank so q is strictly monotone in p
        Q, S, sh = stats(q)
        # iso on S
        iso2 = IsotonicRegression(out_of_bounds="clip", y_min=1e-4, y_max=0.9999).fit(S[etr], ye[etr])
        P = iso2.predict(S) + 1e-7 * S
        out["iso"][te] = (sh * P[:, None]).ravel()[te]
        # gbm on event features
        F = ev_feats(Q, S, sh)
        prm = dict(objective="binary", learning_rate=0.03, num_leaves=15, min_data_in_leaf=200, feature_fraction=0.8,
                   bagging_fraction=0.8, bagging_freq=1, verbose=-1, seed=rep)
        m = lgb.train(prm, lgb.Dataset(F[etr], ye[etr]), 400)
        P = m.predict(F)
        out["gbm"][te] = (sh * P[:, None]).ravel()[te]
        # gbm on context only + log S (does the blend's own S already carry all of the context?)
        m2 = lgb.train(prm, lgb.Dataset(np.column_stack([np.log(S), ctx_e])[etr], ye[etr]), 400)
        P2 = m2.predict(np.column_stack([np.log(S), ctx_e]))
        out["gbm_ctxonly"][te] = (sh * P2[:, None]).ravel()[te]
        # temp grid on train fold
        lS = np.log(S); lsh = np.log(sh)
        best = None
        for a in (0.6, 0.8, 0.9, 1.0, 1.1, 1.25, 1.5):
            for T in (0.7, 0.85, 1.0, 1.15, 1.3):
                s = (a * lS[:, None] + T * lsh).ravel()
                auc = roc_auc_score(y[tr], s[tr])
                if best is None or auc > best[0]:
                    best = (auc, a, T)
        _, a, T = best
        out["temp"][te] = (a * lS[:, None] + T * lsh).ravel()[te]
        if rep == 0:
            print(f"  fold {f}: temp best a={a} T={T}", flush=True)
        # row-level
        rk = np.argsort(np.argsort(-Q, 1), 1)
        Fr = np.column_stack([np.log(q / (1 - q)), lsh.ravel(), np.repeat(lS, 10), rk.ravel(),
                              np.repeat(sh.max(1), 10), np.repeat(ctx_e, 10, 0)])
        m3 = lgb.train(dict(prm, num_leaves=31, min_data_in_leaf=500), lgb.Dataset(Fr[tr], y[tr]), 400)
        out["row"][te] = m3.predict(Fr[te])
    # per-fold-pair AUC: average over the two halves to mimic held-out
    for k in res:
        if k == "base":
            v = [roc_auc_score(y[fr == f], p[fr == f]) for f in (0, 1)]
        elif k == "share":
            Q, S, sh = stats(p); v = [roc_auc_score(y[fr == f], sh.ravel()[fr == f]) for f in (0, 1)]
        elif k == "oracle_any":
            Q, S, sh = stats(p); s = (sh * (0.5 + ye[:, None])).ravel()
            v = [roc_auc_score(y[fr == f], s[fr == f]) for f in (0, 1)]
        else:
            v = [roc_auc_score(y[fr == f], out[k][fr == f]) for f in (0, 1)]
        res[k].append(np.mean(v))
    print(f"rep {rep}: " + " ".join(f"{k} {res[k][-1]:.5f}" for k in res), flush=True)

b = np.array(res["base"])
for k in res:
    d = np.array(res[k]) - b
    print(f"{k:12s} {np.mean(res[k]):.5f}  delta vs base {d.mean():+.5f}  reps {np.round(d, 5)}")
Q, S, sh = stats(p)
print(f"event AUC of S (rank blend) {roc_auc_score(ye, S):.4f}")
