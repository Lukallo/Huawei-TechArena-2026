#!/usr/bin/env python3
"""Q5: repeat-row specialist (rows with in_hist_cnt > 0), blended into the base on repeat rows only.

Peak RAM well under 2 GB: caches are memory-mapped and read in 300k-row chunks; only repeat rows are kept.
Extra features (exact algebra on cached columns, pre-cutoff only):
  - LOO taste: sphere vectors have norm 3, SVD vectors norm 1, so removing the candidate's own clicks from the
    history / full-log means is exact: sph_hist_loo, sph_full_loo, sph_roc_loo, svd_mean_loo, taste inflation.
  - competitor log-sum-exp over the other 9 candidates (sph_roc, ft_roc, postU_pclick, postJ_pclick logits),
    candidate minus that LSE, number of other repeat candidates in the slate.
  - count / recency interactions.

  MODE=val  python r5l_q5_spec.py   # train on pt2tsx24_Xtr repeat rows, score VAL_DAY=4 -> data/r5l_q5_va.npz
  MODE=eval python r5l_q5_spec.py   # train on final_Xtr repeat rows, score final_Xev  -> data/r5l_q5_ev.npz
"""
import os
import time

import lightgbm as lgb
import numpy as np

F32 = np.float32
MODE = os.environ.get("MODE", "val")
NT = int(os.environ.get("N_THREADS", 6))
cols = open("data/pt2tsf20_cols.txt").read().split(); ci = cols.index
lg = lambda p: np.log(np.clip(p, 1e-6, 1 - 1e-6) / (1 - np.clip(p, 1e-6, 1 - 1e-6)))


def extra(X):
    """X: rows of whole events (multiple of 10). Returns dict of extra columns for every row."""
    g = lambda c: X[:, ci(c)].astype(np.float64)
    cnt, hl, U, cuj = g("in_hist_cnt"), g("h_len"), g("u_lc_all"), g("ui_lc")
    F = {}
    nh = hl - cnt
    F["sph_hist_loo"] = np.where(nh > 0, (hl * g("sph_hist") - 9 * cnt) / np.maximum(nh, 1), np.nan)
    F["svd_mean_loo"] = np.where(nh > 0, (hl * g("svd_mean_cos") - cnt) / np.maximum(nh, 1), np.nan)
    nf = U - cuj
    sfl = np.where(nf > 0, (U * g("sph_full") - 9 * cuj) / np.maximum(nf, 1), np.nan)
    F["sph_full_loo"] = sfl
    F["sph_roc_loo"] = g("sph_roc") - g("sph_full") + np.nan_to_num(sfl)
    F["sph_infl"] = g("sph_full") - np.nan_to_num(sfl)
    F["sph_hist_infl"] = g("sph_hist") - np.nan_to_num(F["sph_hist_loo"])
    F["n_other_hist"] = nh
    F["n_other_full"] = nf
    # competitor LSE over the other 9 candidates
    rep = (cnt > 0).reshape(-1, 10)
    F["n_rep_others"] = (rep.sum(1, keepdims=True) - rep).ravel()
    for nm, s in (("sphroc", g("sph_roc")), ("ftroc", g("ft_roc")), ("postU", lg(g("postU_pclick"))),
                  ("postJ", lg(g("postJ_pclick"))), ("cnt", np.log1p(cnt))):
        S = s.reshape(-1, 10); mx = S.max(1, keepdims=True); e = np.exp(S - mx)
        oth = np.log(np.maximum(e.sum(1, keepdims=True) - e, 1e-12)) + mx
        F[f"comp_lse_{nm}"] = oth.ravel()
        F[f"own_minus_lse_{nm}"] = (S - oth).ravel()
    # count / recency interactions
    age = g("in_hist_age_h")
    F["cnt_frac_hist"] = cnt / np.maximum(hl, 1)
    F["cnt_frac_full"] = cuj / np.maximum(U, 1)
    F["log_age"] = np.log1p(np.where(cnt > 0, age, np.nan))
    F["age_minus_last"] = np.where(cnt > 0, age - g("h_since_last_h"), np.nan)
    F["cnt_x_d6"] = cnt * np.exp(-age / 6); F["cnt_x_d24"] = cnt * np.exp(-age / 24); F["cnt_x_d168"] = cnt * np.exp(-age / 168)
    F["rank_over_cnt"] = g("in_hist_rank") / np.maximum(cnt, 1)
    F["ui_skips"] = g("ui_imp") - g("ui_clk")
    F["ui_ctr_s"] = (g("ui_clk") + 0.3) / (g("ui_imp") + 1)
    F["age_since_cut"] = age - g("hrs_since_cut")
    return {k: v.astype(F32) for k, v in F.items()}


def load_rep(path, ev_keep=None):
    """Repeat rows of a cache: (row index, X 141, extra block). Chunked memmap read."""
    X = np.load(path, mmap_mode="r"); n = X.shape[0]; CH = 300000
    idx, xs, es = [], [], []
    for s in range(0, n, CH):
        xc = np.asarray(X[s:s + CH], dtype=F32); m = xc[:, ci("in_hist_cnt")] > 0
        ex = extra(xc)
        idx.append(np.nonzero(m)[0] + s); xs.append(xc[m]); es.append(np.column_stack([ex[k][m] for k in sorted(ex)]))
        del xc, ex
    return np.concatenate(idx), np.concatenate(xs), np.concatenate(es), sorted(extra(np.zeros((10, len(cols)), F32)))


PRM = dict(objective="binary", learning_rate=0.03, num_leaves=31, min_data_in_leaf=100, feature_fraction=0.7,
           bagging_fraction=0.8, bagging_freq=1, lambda_l2=10, verbose=-1, num_threads=NT, seed=0)


def fit(Xr, yr, ur, rounds=None):
    """Inner user split (20%) for early stopping unless rounds is given."""
    if rounds is None:
        va = (ur * 2654435761 % 1000003) % 5 == 0
        m = lgb.train(PRM, lgb.Dataset(Xr[~va], yr[~va]), 4000, valid_sets=[lgb.Dataset(Xr[va], yr[va])],
                      callbacks=[lgb.early_stopping(200, verbose=False)])
        return m, m.best_iteration
    return lgb.train(PRM, lgb.Dataset(Xr, yr), rounds), rounds


t0 = time.time()
if MODE == "val":
    T = np.load("data/train.npz"); ru = T["r_user"]
    Rtr = np.load("data/pt2tsx24_Rtr.npy"); ytr = np.load("data/pt2tsx24_ytr.npy")
    i_tr, X_tr, E_tr, enames = load_rep("data/pt2tsx24_Xtr.npy")
    y_r, u_r = ytr[i_tr].astype(F32), ru[Rtr[i_tr]].astype(np.int64)
    print(f"train repeat rows {len(i_tr):,} CTR {y_r.mean():.4f}  ({time.time()-t0:.0f}s)", flush=True)
    i_va, X_va, E_va, _ = load_rep("data/pt2tsx24_Xva.npy")
    yva = np.load("data/pt2tsx24_yva.npy")
    out = {"idx": i_va}
    for arm, (A, B) in {"full": (np.hstack([X_tr, E_tr]), np.hstack([X_va, E_va])), "base141": (X_tr, X_va)}.items():
        m, it = fit(A, y_r, u_r)
        p = m.predict(B, raw_score=True)
        from sklearn.metrics import roc_auc_score
        print(f"  arm {arm}: {it} rounds, within-repeat val AUC {roc_auc_score(yva[i_va], p):.5f}  ({time.time()-t0:.0f}s)", flush=True)
        out[arm] = p.astype(np.float64); out[f"{arm}_rounds"] = it
        if arm == "full":
            imp = m.feature_importance("gain"); nm = cols + enames
            top = np.argsort(-imp)[:25]
            print("  top gain:", ", ".join(f"{nm[j]}:{imp[j] / imp.sum():.3f}" for j in top), flush=True)
    np.savez("data/r5l_q5_va.npz", **out, E_va=E_va, enames=np.array(enames))
    print(f"saved data/r5l_q5_va.npz ({time.time()-t0:.0f}s)")
else:
    rounds = int(os.environ.get("ROUNDS", 0)) or int(np.load("data/r5l_q5_va.npz")["full_rounds"])
    T = np.load("data/train.npz"); ru = T["r_user"]
    Rtr = np.load("data/final_Rtr.npy"); ytr = np.load("data/final_ytr.npy")
    i_tr, X_tr, E_tr, enames = load_rep("data/final_Xtr.npy")
    y_r = ytr[i_tr].astype(F32)
    print(f"final train repeat rows {len(i_tr):,} CTR {y_r.mean():.4f}, rounds {rounds}  ({time.time()-t0:.0f}s)", flush=True)
    # final_Xtr has about twice the repeat rows of pt2tsx24_Xtr: scale rounds with sqrt of the data ratio
    scale = float(os.environ.get("ROUND_SCALE", 1.0))
    m, _ = fit(np.hstack([X_tr, E_tr]), y_r, None, int(rounds * scale))
    del X_tr, E_tr
    i_ev, X_ev, E_ev, _ = load_rep("data/final_Xev.npy")
    p = m.predict(np.hstack([X_ev, E_ev]), raw_score=True)
    np.savez("data/r5l_q5_ev.npz", idx=i_ev, full=p.astype(np.float64))
    print(f"eval repeat rows {len(i_ev):,}; saved data/r5l_q5_ev.npz ({time.time()-t0:.0f}s)")
