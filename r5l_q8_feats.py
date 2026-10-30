#!/usr/bin/env python3
"""Q8: event-clock (hour-decayed) history taste and repeat features, standalone gate + residual on tsf20.

Every pre-cutoff click k of the user gets weight exp(-dt_k / tau), dt_k = hours from the click to the target event,
tau in {24, 72, 168, inf} h. Applied to:
  * the ft taste (mean of fine-tuned item vectors, + item bias), plain and Rocchio (skips decayed the same way);
  * the 8-sphere taste (sphfit vectors), Rocchio;
  * repeat evidence: sum of decayed weights of the candidate's own past clicks (full pre-cutoff log, not the window);
  * the decayed evidence mass log1p(sum w) (normalised tastes are invariant to a common shift of all ages, so the
    delay since the cutoff enters only through this mass and through the repeat sums).
Co-click profiles are not rebuilt: pipeline COCLICK=1 already has day-decayed co-click sums (cf_cos_d1/d7) and its
gate was -0.0001 (logs_pt2/gates.out).

  VAL_DAY=4 K=20 python r5l_q8_feats.py          # standalone (K=14 and K=20 vectors) + residual on tsf20 LGB
Outputs data/r5l_q8_va.npz (features in pt2tsf20_Rva order), logs to stdout.
"""
import os
import sys

import numpy as np
import scipy.sparse as sp
from sklearn.metrics import roc_auc_score as AUC

DAY, T0 = 86400, 1737331200
NU, NI = 54456, 50000
F32 = np.float32
TAUS = (24.0, 72.0, 168.0, np.inf)


def click_log(T, E):
    """Same construction as pipeline.build_click_log: history columns of train+eval plus train clicks, deduped by
    (user, item, minute)."""
    us, its, tss = [], [], []
    for D in (T, E):
        h_ev = np.repeat(np.arange(len(D["e_ts"]), dtype=np.int32), np.diff(D["h_off"]))
        us.append(D["e_user"][h_ev]); its.append(D["h_item"]); tss.append(D["h_ts"])
    r_ts = T["e_ts"][T["r_ev"]]; m = T["r_click"] == 1
    us.append(T["r_user"][m]); its.append(T["r_item"][m]); tss.append(r_ts[m])
    u = np.concatenate(us).astype(np.int64); i = np.concatenate(its).astype(np.int64); ts = np.concatenate(tss)
    m0 = ts.min() // 60
    key = np.unique(((u * NI + i) << 17) | (ts // 60 - m0))
    ts = ((key & ((1 << 17) - 1)) + m0) * 60; ui = key >> 17
    return (ui // NI).astype(np.int64), (ui % NI).astype(np.int64), ts


def decay_feats(T, E, c, u, it, t, vecs, taus=TAUS):
    """u, it, t: per-row user, candidate item, event time (s). vecs: {name: (V, b or None)}. Rows are grouped by
    event in blocks of 10. Uses only clicks/impressions with time < c."""
    lu, li, lt = click_log(T, E)
    m = lt < c; lu, li, lt = lu[m], li[m], lt[m]
    r_ts = T["e_ts"][T["r_ev"]]; ms = (r_ts < c) & (T["r_click"] == 0)
    su, si, st = T["r_user"][ms].astype(np.int64), T["r_item"][ms].astype(np.int64), r_ts[ms]
    tu = np.full(NU, np.nan); tu[u] = t                       # one target event per user
    assert np.allclose(tu[u], t), "more than one target event per user"
    okc = ~np.isnan(tu[lu]); oks = ~np.isnan(tu[su])
    dtc = (tu[lu[okc]] - lt[okc]) / 3600.0; dts = (tu[su[oks]] - st[oks]) / 3600.0
    assert (dtc > 0).all() and (dts > 0).all()
    F = {}
    for tau in taus:
        tg = "inf" if np.isinf(tau) else f"{int(tau)}"
        wc = np.ones_like(dtc) if np.isinf(tau) else np.exp(-dtc / tau)
        ws = np.ones_like(dts) if np.isinf(tau) else np.exp(-dts / tau)
        Wc = sp.csr_matrix((wc, (lu[okc], li[okc])), shape=(NU, NI))   # duplicates summed
        Ws = sp.csr_matrix((ws, (su[oks], si[oks])), shape=(NU, NI))
        mc = np.asarray(Wc.sum(1)).ravel(); ms_ = np.asarray(Ws.sum(1)).ravel()
        # effective counts: with tau=inf these are the raw counts used by the pipeline's Rocchio shrink
        F[f"dc_mass_{tg}"] = np.log1p(mc[u]).astype(F32)
        rep = np.asarray(Wc[u, it]).ravel()
        F[f"dc_rep_{tg}"] = rep.astype(F32)
        for nm, (V, b) in vecs.items():
            Qc = (Wc @ V) / np.maximum(mc, 1e-12)[:, None]; Qs = (Ws @ V) / np.maximum(ms_, 1e-12)[:, None]
            # Rocchio shrink on the effective skip count (same 0.8 * n/(n+50) form as the pipeline, n = mass)
            neff_s = ms_
            qr = Qc - 0.8 * (neff_s / (neff_s + 50))[:, None] * Qs
            bb = 0 if b is None else b[it, 0]
            F[f"dc_{nm}_full_{tg}"] = ((Qc[u] * V[it]).sum(1) + bb).astype(F32)
            F[f"dc_{nm}_roc_{tg}"] = ((qr[u] * V[it]).sum(1) + bb).astype(F32)
    for k in list(F):
        if k.startswith("dc_mass"):
            continue
        v = F[k].reshape(-1, 10)
        F[k + "_dmax"] = (v - v.max(1, keepdims=True)).ravel().astype(F32)
    return F


def within_auc(y, s):
    """Mean per-event AUC over clicked events (ties at 0.5)."""
    Y = y.reshape(-1, 10); S = s.reshape(-1, 10); ok = Y.max(1) == 1
    Y, S = Y[ok], S[ok]
    sp_ = (S * Y).sum(1) / np.maximum(Y.sum(1), 1)
    gt = (S < sp_[:, None]) & (Y == 0); eq = (S == sp_[:, None]) & (Y == 0)
    return float(((gt.sum(1) + 0.5 * eq.sum(1)) / np.maximum((Y == 0).sum(1), 1)).mean())


def load_vecs(c, k):
    f = np.load(f"data/ft_c{int(c)}_k{k}_r0.4_c0.35_e8_w0.5s1t0.npz")
    Vs = (np.load(f"data/sphfit_c{int(c)}_k{k}_prod.npy") * 3.0).astype(F32)
    return {f"ft{k}": (f["V"].astype(F32), f["b"].astype(F32)), f"sph{k}": (Vs, None)}


if __name__ == "__main__":
    import lightgbm as lgb
    vd = int(os.environ.get("VAL_DAY", 4)); c = T0 + vd * DAY
    T = dict(np.load("data/train.npz")); E = dict(np.load("data/eval.npz"))
    R = np.load("data/pt2tsf20_Rva.npy"); y = np.load("data/pt2tsf20_yva.npy").astype(np.float64)
    assert (T["r_click"][R] == y).all()
    u = T["r_user"][R].astype(np.int64); it = T["r_item"][R].astype(np.int64); t = T["e_ts"][T["r_ev"][R]]
    out = "data/r5l_q8_va.npz"
    if os.path.exists(out) and not os.environ.get("REBUILD"):
        F = dict(np.load(out))
    else:
        vecs = {**load_vecs(c, 14), **load_vecs(c, 20)}
        F = decay_feats(T, E, c, u, it, t, vecs)
        np.savez(out, **F)
    print(f"{len(F)} feature columns", flush=True)
    X = np.load("data/pt2tsf20_Xva.npy", mmap_mode="r"); cols = open("data/pt2tsf20_cols.txt").read().split()
    g = lambda nm: np.asarray(X[:, cols.index(nm)])
    hrs = g("hrs_since_cut")
    print(f"check: corr(dc_ft20_full_inf, cache ft_full) {np.corrcoef(F['dc_ft20_full_inf'], g('ft_full'))[0, 1]:.4f}; "
          f"corr(dc_ft20_roc_inf, ft_roc) {np.corrcoef(F['dc_ft20_roc_inf'], g('ft_roc'))[0, 1]:.4f}; "
          f"corr(dc_sph20_roc_inf, sph_roc) {np.corrcoef(F['dc_sph20_roc_inf'], g('sph_roc'))[0, 1]:.4f}")
    coh = {"all": np.ones(len(y), bool), "d0-24": hrs < 24, "d24-48": (hrs >= 24) & (hrs < 48), "d48+": hrs >= 48}

    # ---- 1. standalone structural score: within-event AUC (clicked events) and global AUC, by delay cohort
    print("\nstandalone: within-event AUC by delay cohort | global AUC all")
    for nm in ("ft14_roc", "ft14_full", "sph14_roc", "ft20_roc", "sph20_roc"):
        for tg in ("24", "72", "168", "inf"):
            s = F[f"dc_{nm}_{tg}"]
            w = "  ".join(f"{ck} {within_auc(y[m_], s[m_]):.5f}" for ck, m_ in coh.items())
            print(f"  {nm:10s} tau={tg:4s} {w} | global {AUC(y, s):.5f}", flush=True)
    # repeat: on rows with any prior click of the candidate, within-repeat-rows AUC
    rr = F["dc_rep_inf"] > 0
    print(f"\nrepeat rows {rr.sum()} (pos {y[rr].sum():.0f}); AUC within repeat rows:")
    for tg in ("24", "72", "168", "inf"):
        print(f"  dc_rep_{tg:4s} {AUC(y[rr], F[f'dc_rep_{tg}'][rr]):.5f}   cache in_hist_cnt {AUC(y[rr], g('in_hist_cnt')[rr]):.5f}"
              f"   -in_hist_age_h {AUC(y[rr], -g('in_hist_age_h')[rr]):.5f}")
    if os.environ.get("NO_RESID"):
        sys.exit()

    # ---- 2. residual LightGBM on logit(tsf20 LGB), 2-fold by user, paired bootstrap, by delay cohort
    base = np.load("data/pt2tsf20_pva_lgb.npy")
    logit = lambda p: np.log(np.clip(p, 1e-7, 1 - 1e-7) / (1 - np.clip(p, 1e-7, 1 - 1e-7)))
    fold = (u * 2654435761 % 1000003) % 2
    prm = dict(objective="binary", learning_rate=0.02, num_leaves=31, min_data_in_leaf=500, feature_fraction=0.5,
               bagging_fraction=0.8, bagging_freq=1, lambda_l2=10, verbose=-1,
               num_threads=int(os.environ.get("N_THREADS", 6)))
    z0 = logit(base)
    keys20 = sorted(k for k in F if ("14" not in k))
    arms = {"none": [], "decay_all": keys20,
            "decay_taus_finite": [k for k in keys20 if "inf" not in k],
            "repeat_mass_only": [k for k in keys20 if k.startswith(("dc_rep", "dc_mass"))]}
    Xb = np.asarray(X, dtype=F32)
    res = {}
    for a, ks in arms.items():
        Xa = np.column_stack([Xb] + [F[k][:, None] for k in ks]) if ks else Xb
        zz = np.empty(len(y))
        for f in (0, 1):
            tr, te = fold != f, fold == f
            mdl = lgb.train(prm, lgb.Dataset(Xa[tr], y[tr], init_score=z0[tr]), 300)
            zz[te] = mdl.predict(Xa[te], raw_score=True) + z0[te]
        del Xa
        res[a] = zz
        print(f"  {a:20s} ({len(ks):2d} cols) residual global {AUC(y, zz):.5f}  "
              + "  ".join(f"{ck} {AUC(y[m_], zz[m_]):.5f}" for ck, m_ in coh.items() if ck != "all"), flush=True)
    uu, inv = np.unique(u, return_inverse=True); rng = np.random.default_rng(0)
    wts = [np.bincount(rng.integers(0, len(uu), len(uu)), minlength=len(uu))[inv] for _ in range(150)]
    for a in list(arms)[1:]:
        for ck, m_ in coh.items():
            d = [AUC(y[m_], res[a][m_], sample_weight=w[m_]) - AUC(y[m_], res["none"][m_], sample_weight=w[m_]) for w in wts[:150 if ck == "all" else 60]]
            print(f"  {a:20s} {ck:7s} vs none: {np.mean(d):+.5f} [{np.percentile(d, 2.5):+.5f}, {np.percentile(d, 97.5):+.5f}]", flush=True)
    np.save("data/r5l_q8_resid_va.npy", res["decay_all"])
