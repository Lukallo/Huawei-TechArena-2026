#!/usr/bin/env python3
"""Real-vs-twin classifier (classifier two-sample test, Lopez-Paz & Oquab 2017, arXiv 1610.06545), issue #23.

If our assumptions (static taste, MNL over the slate + no-click, repeat bonus) were the generator, no classifier could
tell real data from the pinned twin (data/twin_b5.75) beyond the twin's estimation noise. Where it can, the features it
uses point at what the twin (and our model) leaves out.

The twin shares the real users, timestamps and slates (except 2.6% of candidates swapped to keep re-shown clicks), so
almost all the difference is in the outcomes. Each test is run twice: with the click label and without it. The gain
from adding the label is the part that is about how clicks behave, not about the context.

  A. Pipeline features (all 141 cached VAL_DAY=4 columns) + our LightGBM prediction p. "Residual" test: does
     (features, p, y) separate the worlds better than (features, p)? Then one probe per feature: (f, p, y) vs (f, p).
  B. Raw features the pipeline does not use, built from train.npz for the whole train period, including the user's
     FUTURE (time to next event, whether the item is shown or clicked again later). Same with/without-label test and
     per-feature probes (f, y) vs (f).

Folds are by user (both copies of a user in the same fold); AUC is out of fold. Label 1 = real.

  python twin_discrim.py            # writes data/twin_logs/discrim.txt via tee in the caller
"""
import os
import time

import lightgbm as lgb
import numpy as np
from sklearn.metrics import roc_auc_score

F32 = np.float32
DAY, T0 = 86400, 1737331200
REAL, TWIN = os.environ.get("REAL", "data"), os.environ.get("TWIN", "data/twin_b5.75")
t0 = time.time()
log = lambda *a: print(f"[{time.time() - t0:5.0f}s]", *a, flush=True)
PRM = dict(objective="binary", learning_rate=0.1, num_leaves=63, min_data_in_leaf=200, feature_fraction=0.8,
           bagging_fraction=0.8, bagging_freq=1, lambda_l2=10, verbose=-1, num_threads=14)
PRB = dict(PRM, num_leaves=15, min_data_in_leaf=500)


def fold_of(u):
    return (((u.astype(np.uint64) * np.uint64(2654435761)) % np.uint64(2**32)) >> np.uint64(16) & np.uint64(1)).astype(np.int8)


def cv_auc(X, lab, fold, prm=PRM, rounds=300, imp=False):
    """2-fold out-of-fold AUC of real (1) vs twin (0)."""
    oof = np.zeros(len(lab)); gain = np.zeros(X.shape[1])
    for k in (0, 1):
        tr = fold != k
        b = lgb.train(prm, lgb.Dataset(X[tr], lab[tr], free_raw_data=True), rounds)
        oof[~tr] = b.predict(X[~tr]); gain += b.feature_importance("gain")
    a = roc_auc_score(lab, oof)
    return (a, gain / gain.sum()) if imp else a


def probes(F, names, base, y, lab, fold, top=25):
    """Per feature: AUC(f, base, y) - AUC(f, base). Positive = the click law along f differs between worlds."""
    out = []
    for j, n in enumerate(names):
        cols = [F[:, j:j + 1]] + ([base[:, None]] if base is not None else [])
        Xa = np.hstack(cols).astype(F32); Xb = np.hstack([Xa, y[:, None].astype(F32)])
        a0, a1 = cv_auc(Xa, lab, fold, PRB, 60), cv_auc(Xb, lab, fold, PRB, 60)
        out.append((a1 - a0, a1, a0, n))
    out.sort(reverse=True)
    log(f"  per-feature probes, top {top} by label gain (AUC with label - without):")
    for d, a1, a0, n in out[:top]:
        log(f"    {n:28s} +{d:.4f}   ({a0:.4f} -> {a1:.4f})")
    return out


# ================================================================ A: pipeline features at the VAL_DAY=4 split
if not os.environ.get("SKIP_A"):
    log("A. pipeline features (VAL_DAY=4 rows, first event per user after day 4)")
    cols = open(f"{REAL}/ovn_cols.txt").read().split()
    XA, YA, PA = [], [], []
    for d in (REAL, TWIN):
        XA.append(np.load(f"{d}/ovn_Xva.npy").astype(F32)); YA.append(np.load(f"{d}/ovn_yva.npy").astype(F32))
        PA.append(np.load(f"{d}/ovn_pva_lgb.npy").astype(F32))
    R = np.load(f"{REAL}/ovn_Rva.npy"); assert (R == np.load(f"{TWIN}/ovn_Rva.npy")).all()
    uA = np.load(f"{REAL}/train.npz")["r_user"][R]
    n = len(R); lab = np.r_[np.ones(n), np.zeros(n)]; fold = np.r_[fold_of(uA), fold_of(uA)]
    X = np.vstack(XA); y = np.r_[YA[0], YA[1]]; p = np.r_[PA[0], PA[1]]; del XA
    log(f"  {n:,} rows per world; CTR real {YA[0].mean():.4f} twin {YA[1].mean():.4f}; "
        f"LightGBM AUC on own world: real {roc_auc_score(YA[0], PA[0]):.4f} twin {roc_auc_score(YA[1], PA[1]):.4f}")
    a_x = cv_auc(X, lab, fold)
    a_xp = cv_auc(np.hstack([X, p[:, None]]), lab, fold)
    a_full, g = cv_auc(np.hstack([X, p[:, None], y[:, None], (y - p)[:, None]]), lab, fold, imp=True)
    log(f"  AUC features only {a_x:.4f} | + p {a_xp:.4f} | + p, y, y-p {a_full:.4f}  -> label gain {a_full - a_xp:+.4f}")
    names = cols + ["p", "y", "resid"]
    log("  top importances (with label): " + ", ".join(f"{names[j]} {g[j]:.3f}" for j in np.argsort(-g)[:15]))
    probes(X, cols, p, y, lab, fold)
    del X


# ================================================================ B: raw features, whole train period
log("B. raw features from train.npz (half the users, to fit in memory)")


def raw(d):
    T = np.load(f"{d}/train.npz")
    ev_u, ts = T["e_user"], T["e_ts"].astype(np.int64); ne = len(ts)
    ro = np.argsort(T["r_ev"], kind="stable").reshape(-1, 10)
    C = T["r_item"][ro].astype(np.int64); Y = T["r_click"][ro].astype(np.int8)
    off = T["h_off"]; hl = np.diff(off); hts = T["h_ts"]
    keep = ((ev_u.astype(np.uint64) * np.uint64(40503)) % np.uint64(2)) == 0
    NI = int(C.max()) + 1
    f = {}
    E = lambda a: np.repeat(a[:, None], 10, 1)
    f["slot"] = np.tile(np.arange(10), (ne, 1)); f["tb"] = E(T["e_tb"]); f["day_type"] = E(T["e_dt"])
    f["hour"] = E((ts - T0) % DAY // 3600); f["day"] = E((ts - T0) // DAY)
    o = np.lexsort((ts, ev_u)); same_prev = np.r_[False, ev_u[o][1:] == ev_u[o][:-1]]
    same_next = np.r_[ev_u[o][:-1] == ev_u[o][1:], False]
    prev = np.full(ne, -1); nxt = np.full(ne, -1)
    prev[o[same_prev]] = o[np.where(same_prev)[0] - 1]; nxt[o[same_next]] = o[np.where(same_next)[0] + 1]
    rank = np.empty(ne, np.int64); start = np.where(~same_prev)[0]
    rank[o] = np.arange(ne) - np.repeat(start, np.diff(np.r_[start, ne]))
    cnt = np.bincount(ev_u); hasc = Y.max(1)
    f["u_ev_idx"] = E(rank); f["u_n_ev"] = E(cnt[ev_u])
    f["gap_prev_h"] = E(np.where(prev >= 0, (ts - ts[np.maximum(prev, 0)]) / 3600, np.nan))
    f["gap_next_h"] = E(np.where(nxt >= 0, (ts[np.maximum(nxt, 0)] - ts) / 3600, np.nan))       # future
    f["prev_has"] = E(np.where(prev >= 0, hasc[np.maximum(prev, 0)], -1))
    f["next_has"] = E(np.where(nxt >= 0, hasc[np.maximum(nxt, 0)], -1))                         # future
    f["h_len"] = E(hl)
    f["since_click_h"] = E(np.where(hl > 0, (ts - hts[np.maximum(off[1:] - 1, 0)]) / 3600, np.nan))
    # per-row keys
    tsr = E(ts - T0); u = E(ev_u).astype(np.int64)
    def group_stats(gkey, tag):
        """impressions/clicks of the group before and after this row's timestamp, recency, next showing."""
        k = gkey.ravel() * 2**20 + tsr.ravel() // 60
        s = np.argsort(k, kind="stable"); ks = k[s]; cs = np.r_[0, np.cumsum(Y.ravel()[s])]
        g = gkey.ravel()[s]
        lo = np.searchsorted(ks, k, "left"); hi = np.searchsorted(ks, k, "right")
        g0 = np.searchsorted(ks, gkey.ravel() * 2**20, "left"); g1 = np.searchsorted(ks, (gkey.ravel() + 1) * 2**20, "left")
        imp_b = lo - g0; clk_b = cs[lo] - cs[g0]; imp_a = g1 - hi; clk_a = cs[g1] - cs[hi]
        tm = ks % 2**20
        last = np.where(lo > g0, (k % 2**20 - tm[np.maximum(lo - 1, 0)]) / 60, np.nan)
        nxt_ = np.where(hi < g1, (tm[np.minimum(hi, len(ks) - 1)] - k % 2**20) / 60, np.nan)
        h1 = lo - np.searchsorted(ks, k - 60, "left")
        r = lambda a: a.reshape(ne, 10)
        f[f"{tag}_imp_b"] = r(imp_b); f[f"{tag}_clk_b"] = r(clk_b); f[f"{tag}_imp_a"] = r(imp_a)
        f[f"{tag}_clk_a"] = r(clk_a); f[f"{tag}_last_h"] = r(last); f[f"{tag}_next_h"] = r(nxt_)
        f[f"{tag}_ctr_b"] = r((clk_b + 1) / (imp_b + 10))
        if tag == "i":
            f["i_imp_1h"] = r(h1)
            first = np.full(NI, 0); first[g[::-1]] = (ks[::-1] % 2**20)
            f["i_age_h"] = r((k % 2**20 - first[gkey.ravel()]) / 60)
    group_stats(C, "i")                          # item
    group_stats(u * NI + C, "ui")                # user-item: shown/clicked before and after, last/next showing
    # in_hist left out: the twin's warm-up history is synthetic (almost no repeats), so it separates the worlds trivially
    for nm in ("i_imp_b", "i_ctr_b", "i_age_h", "ui_imp_b"):                                  # within-slate ranks
        f[nm + "_rk"] = np.argsort(np.argsort(-np.nan_to_num(f[nm], nan=-1), 1), 1)
    names = list(f)
    F = np.stack([f[nm][keep].ravel().astype(F32) for nm in names], 1)
    return F, Y[keep].ravel(), np.repeat(ev_u[keep], 10), names


FR, yR, uR, names = raw(REAL); log(f"  real built: {FR.shape}")
FT_, yT, uT, _ = raw(TWIN); log(f"  twin built: {FT_.shape}")
assert (uR == uT).all()
F = np.vstack([FR, FT_]); y = np.r_[yR, yT].astype(F32); del FR, FT_
lab = np.r_[np.ones(len(yR)), np.zeros(len(yT))]; fold = np.r_[fold_of(uR), fold_of(uT)]
log(f"  {len(yR):,} rows per world, {len(names)} raw features; CTR real {yR.mean():.4f} twin {yT.mean():.4f}")
FUT = {"gap_next_h", "next_has", "i_imp_a", "i_clk_a", "i_next_h", "ui_imp_a", "ui_clk_a", "ui_next_h"}
past = np.array([nm not in FUT for nm in names])
b0 = cv_auc(F[:, past], lab, fold); b1 = cv_auc(np.hstack([F[:, past], y[:, None]]), lab, fold)
log(f"  PAST-ONLY: AUC raw features only {b0:.4f} | + y {b1:.4f}  -> label gain {b1 - b0:+.4f}")
a0 = cv_auc(F, lab, fold); a1, g = cv_auc(np.hstack([F, y[:, None]]), lab, fold, imp=True)
log(f"  WITH FUTURE: AUC raw features only {a0:.4f} | + y {a1:.4f}  -> label gain {a1 - a0:+.4f}")
nm2 = names + ["y"]
log("  top importances (with label): " + ", ".join(f"{nm2[j]} {g[j]:.3f}" for j in np.argsort(-g)[:15]))
sub = np.random.default_rng(0).random(len(y)) < 0.35                                          # probes on a subsample
probes(F[sub], names, None, y[sub], lab[sub], fold[sub], top=len(names))
log("done")
