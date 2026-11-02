#!/usr/bin/env python3
"""Feature pipeline + LightGBM for TechArena click prediction.

Every feature for a target event is computed "as of" a cutoff c, using only
  * labelled train rows with event time < c, and
  * the global click log (rebuilt from all history columns + train clicks) with time < c,
  * plus the event's own history (which only contains clicks strictly before the event).

Training mimics the official setup: for several cutoffs c, the targets are each
user's FIRST event at or after c.

  python pipeline.py val     # train on cutoffs day1..day5, validate on first events of day 6
  python pipeline.py final   # train on cutoffs day1..day6, predict evaluation.csv
"""
import os
import sys
import time

import lightgbm as lgb
import numpy as np
import scipy.sparse as sp
from scipy.sparse.linalg import svds
from sklearn.metrics import roc_auc_score

from mf import score_mf, train_mf
from softmax_ft import finetune, finetune_log

DAY = 86400
T0 = 1737331200          # 2025-01-20 00:00 UTC
CUT = T0 + 7 * DAY       # 2025-01-27 00:00 UTC
HL = 20
K_SVD = int(os.environ.get("K_SVD", 12))
SVD_ROW = float(os.environ.get("SVD_ROW", 0.4))   # user-row normalization exponent
SVD_COL = float(os.environ.get("SVD_COL", 0.35))  # item-popularity damping exponent
DECAY = float(os.environ.get("DECAY", 1.0))       # per-position history weight (1 = uniform)
F32 = np.float32
# LightGBM threads; more threads than cores oversubscribes the CPU (2.4x slower on 4 cores)
N_THREADS = int(os.environ.get("N_THREADS", min(12, os.cpu_count() or 1)))

t_start = time.time()


def env_on(name):
    """Switch flags such as BAG=1 or CACHE_X=1: on when set to anything but "0" (so BAG=0 means off)."""
    return os.environ.get(name, "0") not in ("", "0")


def log(*a):
    print(f"[{time.time()-t_start:6.0f}s]", *a, file=sys.stderr, flush=True)


DATA = os.environ.get("DATA_DIR", "data")  # alternative dataset folder (e.g. the synthetic twin)
meta = np.load(f"{DATA}/meta.npz")
NU, NI = int(meta["n_users"]), int(meta["n_items"])
T = dict(np.load(f"{DATA}/train.npz"))
E = dict(np.load(f"{DATA}/eval.npz"))
for D in (T, E):
    D["r_ts"] = D["e_ts"][D["r_ev"]]
    D["h_ev"] = np.repeat(np.arange(len(D["e_ts"]), dtype=np.int32), np.diff(D["h_off"]))


# ---------------------------------------------------------------- click log
def build_click_log():
    us, its, tss = [], [], []
    for D in (T, E):
        us.append(D["e_user"][D["h_ev"]]); its.append(D["h_item"]); tss.append(D["h_ts"])
    m = T["r_click"] == 1
    us.append(T["r_user"][m]); its.append(T["r_item"][m]); tss.append(T["r_ts"][m])
    u = np.concatenate(us).astype(np.int64); i = np.concatenate(its).astype(np.int64)
    ts = np.concatenate(tss)
    # (user, item, minute) packed into one int64: 17 bits of minutes (~91 days) under the user-item pair. Minutes are
    # absolute (ts // 60), so a click is never moved across a cutoff (cutoffs are whole minutes)
    m0 = ts.min() // 60
    assert ts.max() // 60 - m0 < (1 << 17) and NU * NI < (1 << 46), "click log does not fit the int64 packing"
    key = ((u * NI + i) << 17) | (ts // 60 - m0)
    key = np.unique(key)
    ts = ((key & ((1 << 17) - 1)) + m0) * 60
    ui = key >> 17
    o = np.argsort(ts, kind="stable")
    return (ui[o] // NI).astype(np.int32), (ui[o] % NI).astype(np.int32), ts[o]


L_u, L_i, L_ts = build_click_log()
log(f"click log: {len(L_ts):,} clicks")


def lookup(keys_sorted, vals, q):
    """vals[k] where keys_sorted[k]==q, else 0."""
    if len(keys_sorted) == 0:
        return np.zeros(len(q), F32)
    p = np.searchsorted(keys_sorted, q)
    p = np.minimum(p, len(keys_sorted) - 1)
    ok = keys_sorted[p] == q
    return np.where(ok, vals[p], 0).astype(F32)


def count_keys(k, w=None):
    uk, inv = np.unique(k, return_inverse=True)
    c = np.bincount(inv, minlength=len(uk)).astype(F32)
    s = np.bincount(inv, weights=w, minlength=len(uk)).astype(F32) if w is not None else None
    return uk, c, s


def padded_hist(D, evs):
    """Right-aligned (newest last) history matrices for events evs; -1 / 0 padding."""
    off = D["h_off"]
    n = len(evs)
    H = np.full((n, HL), -1, np.int32)
    HT = np.zeros((n, HL), np.int64)
    ln = (off[evs + 1] - off[evs]).astype(np.int64)
    for j in range(HL):  # j-th from the end
        has = ln > j
        src = off[evs[has] + 1] - 1 - j
        H[has, HL - 1 - j] = D["h_item"][src]
        HT[has, HL - 1 - j] = D["h_ts"][src]
    return H, HT, ln


# ---------------------------------------------------------------- features
def build(c, D, evs, with_label):
    """Features for all 10 rows of each event in evs (event indices into D), as of cutoff c."""
    if (FT_OOF or FT_VALSWAP) and USE_FT and not _B1_INNER and _SPLIT_END is not None:
        return _build_b1(c, D, evs, with_label)   # B1 pre-test hook (off by default; see _build_b1)
    tt = time.time()
    evs = np.sort(evs)
    # rows of these events, grouped by event (10 consecutive rows each)
    sel = np.zeros(len(D["e_ts"]), bool); sel[evs] = True
    rows = np.where(sel[D["r_ev"]])[0]
    rows = rows[np.argsort(D["r_ev"][rows], kind="stable")]
    nR = len(rows)
    ev_of_row = D["r_ev"][rows]
    ev_local = np.searchsorted(evs, ev_of_row)
    u = D["r_user"][rows].astype(np.int64)
    it = D["r_item"][rows].astype(np.int64)
    t = D["r_ts"][rows]
    F = {}

    # --- context
    F["tb"] = D["e_tb"][ev_of_row].astype(F32)
    F["dt"] = D["e_dt"][ev_of_row].astype(F32)
    F["hour"] = ((t % DAY) // 3600).astype(F32)
    F["dow"] = (((t // DAY) + 3) % 7).astype(F32)
    F["hrs_since_cut"] = ((t - c) / 3600).astype(F32)

    # --- labelled train rows before c
    m = T["r_ts"] < c
    Tu, Ti, Ty, Ttb = T["r_user"][m], T["r_item"][m], T["r_click"][m].astype(F32), T["e_tb"][T["r_ev"][m]]
    gctr = Ty.mean()
    i_imp = np.bincount(Ti, minlength=NI).astype(F32); i_clk = np.bincount(Ti, Ty, NI).astype(F32)
    u_imp = np.bincount(Tu, minlength=NU).astype(F32); u_clk = np.bincount(Tu, Ty, NU).astype(F32)
    F["i_imp"] = i_imp[it]; F["i_clk"] = i_clk[it]
    F["i_ctr"] = (i_clk[it] + 20 * gctr) / (i_imp[it] + 20)
    F["u_imp"] = u_imp[u]; F["u_clk"] = u_clk[u]
    F["u_ctr"] = (u_clk[u] + 5 * gctr) / (u_imp[u] + 50)
    # properly smoothed (prior of 50 impressions at the global CTR); the old u_ctr shrinks toward gctr/10
    F["u_ctr2"] = (u_clk[u] + 50 * gctr) / (u_imp[u] + 50)
    uk, uc, us = count_keys(Tu.astype(np.int64) * NI + Ti, Ty)
    q = u * NI + it
    F["ui_imp"] = lookup(uk, uc, q); F["ui_clk"] = lookup(uk, us, q)
    tk, tc, ts_ = count_keys(Ti.astype(np.int64) * 4 + Ttb, Ty)
    qt = it * 4 + D["e_tb"][ev_of_row]
    imp_t, clk_t = lookup(tk, tc, qt), lookup(tk, ts_, qt)
    F["itb_ctr"] = (clk_t + 20 * F["i_ctr"]) / (imp_t + 20)
    # recent item CTR (last 2 days before c)
    m2 = (T["r_ts"][m] >= c - 2 * DAY)
    ri_imp = np.bincount(Ti[m2], minlength=NI).astype(F32); ri_clk = np.bincount(Ti[m2], Ty[m2], NI).astype(F32)
    F["i_ctr_2d"] = (ri_clk[it] + 20 * F["i_ctr"]) / (ri_imp[it] + 20)
    # user's last impression time before c
    last_ev = np.full(NU, -1, np.int64)
    np.maximum.at(last_ev, T["r_user"][m], T["r_ts"][m])
    lu = last_ev[u]
    F["u_since_last_imp_h"] = np.where(lu >= 0, (t - lu) / 3600, 1e4).astype(F32)
    del Tu, Ti, Ty, Ttb

    # --- click log before c
    k = np.searchsorted(L_ts, c)
    lu_, li_, lt_ = L_u[:k], L_i[:k], L_ts[:k]
    for name, w in (("all", None), ("7d", 7), ("1d", 1), ("6h", 0.25)):
        mm = slice(None) if w is None else slice(np.searchsorted(lt_, c - w * DAY), None)
        F[f"i_lc_{name}"] = np.bincount(li_[mm], minlength=NI).astype(F32)[it]
    F["i_lc_trend"] = (F["i_lc_1d"] + 1) / (F["i_lc_7d"] / 7 + 1)
    u_lc = np.bincount(lu_, minlength=NU).astype(F32)
    F["u_lc_all"] = u_lc[u]
    lk, lc, _ = count_keys(lu_.astype(np.int64) * NI + li_)
    F["ui_lc"] = lookup(lk, lc, q)
    i_nusers = np.bincount((lk % NI).astype(np.int64), minlength=NI).astype(F32)
    F["i_nusers"] = i_nusers[it]

    # --- own history
    H, HT, hlen = padded_hist(D, evs)
    Hr, HTr = H[ev_local], HT[ev_local]
    te = D["e_ts"][evs]
    F["h_len"] = hlen[ev_local].astype(F32)
    last_t = HT[:, -1]
    F["h_since_last_h"] = np.where(hlen > 0, (te - last_t) / 3600, 1e4)[ev_local].astype(F32)
    F["h_n_1d"] = ((HT > te[:, None] - DAY) & (H >= 0)).sum(1)[ev_local].astype(F32)
    oldest_t = HT[np.arange(len(evs)), HL - np.maximum(hlen, 1)]
    F["h_span_h"] = np.where(hlen > 1, (te - oldest_t) / 3600, 0)[ev_local].astype(F32)
    nuniq = np.array([len(set(r[r >= 0].tolist())) for r in H], F32)
    F["h_uniq_ratio"] = (nuniq / np.maximum(hlen, 1))[ev_local]
    match = Hr == it[:, None]
    F["in_hist_cnt"] = match.sum(1).astype(F32)
    pos = np.where(match.any(1), HL - 1 - np.argmax(match[:, ::-1], 1), -1)  # newest match index
    F["in_hist_rank"] = np.where(pos >= 0, HL - 1 - pos, 99).astype(F32)  # 0 = most recent click
    F["in_hist_age_h"] = np.where(pos >= 0, (t - HTr[np.arange(nR), np.maximum(pos, 0)]) / 3600, 1e4).astype(F32)
    F["is_last_clicked"] = (Hr[:, -1] == it).astype(F32)
    # popularity of the user's history items (taste for popular vs niche)
    i_lc_all_full = np.bincount(li_, minlength=NI).astype(F32)
    hp = np.where(H >= 0, np.log1p(i_lc_all_full[np.maximum(H, 0)]), np.nan)
    with np.errstate(all="ignore"):
        F["h_pop_mean"] = np.nan_to_num(np.nanmean(hp, 1), nan=-1)[ev_local].astype(F32)
    F["pop_vs_hist"] = np.log1p(F["i_lc_all"]) - F["h_pop_mean"]

    # --- item transitions (consecutive clicks of the same user)
    o = np.lexsort((lt_, lu_))
    a, b, same = li_[o][:-1], li_[o][1:], lu_[o][:-1] == lu_[o][1:]
    trk, trc, _ = count_keys(a[same].astype(np.int64) * NI + b[same])
    out = np.bincount(a[same], minlength=NI).astype(F32)
    tr_sum = np.zeros(nR, F32)
    for j in range(1, 6):
        h = Hr[:, -j].astype(np.int64)
        v = np.where(h >= 0, lookup(trk, trc, h * NI + it) / (out[np.maximum(h, 0)] + 10), 0)
        if j == 1:
            F["tr_last"] = v.astype(F32)
        tr_sum += v * (0.8 ** (j - 1))
    F["tr_sum5"] = tr_sum
    # reverse direction (candidate -> history item), co-occurrence in sessions
    tr_rev = np.zeros(nR, F32)
    for j in range(1, 6):
        h = Hr[:, -j].astype(np.int64)
        tr_rev += np.where(h >= 0, lookup(trk, trc, it * NI + h), 0)
    F["tr_rev5"] = tr_rev / (out[it] + 10)

    if USE_COCLICK:
        # co-click: C[a, b] = users (before c) who clicked both a and b; cosine C / sqrt(pop_a pop_b), diagonal dropped
        tc = time.time()
        Xc = sp.csr_matrix((np.ones(len(lu_), F32), (lu_, li_)), shape=(NU, NI)); Xc.sum_duplicates(); Xc.data[:] = 1
        Cc = (Xc.T @ Xc).tocoo()
        pop_c = np.asarray(Xc.sum(0)).ravel().astype(F32)
        off = Cc.row != Cc.col
        ck = Cc.row[off].astype(np.int64) * NI + Cc.col[off]; o = np.argsort(ck)
        ck, cv = ck[o], Cc.data[off][o].astype(F32)
        del Xc, Cc
        cos_s = np.zeros(nR, F32); cos_m = np.zeros(nR, F32); cos_d1 = np.zeros(nR, F32); cos_d7 = np.zeros(nR, F32)
        cnt_l = np.zeros(nR, F32); cos_last = np.zeros(nR, F32)
        for j in range(HL):
            h = Hr[:, j].astype(np.int64); okh = h >= 0
            cnt = np.where(okh, lookup(ck, cv, np.maximum(h, 0) * NI + it), 0)
            cs = cnt / np.sqrt(np.maximum(pop_c[np.maximum(h, 0)] * pop_c[it], 1))
            age_d = np.where(okh, (t - HTr[:, j]) / DAY, 1e3)
            cos_s += cs; cos_m = np.maximum(cos_m, cs); cnt_l += np.log1p(cnt)
            cos_d1 += cs * np.exp(-age_d); cos_d7 += cs * np.exp(-age_d / 7)
            if j == HL - 1:
                cos_last = cs.astype(F32)
        n_h = np.maximum((Hr >= 0).sum(1), 1)
        F["cf_cos_mean"] = cos_s / n_h; F["cf_cos_max"] = cos_m; F["cf_cos_d1"] = cos_d1; F["cf_cos_d7"] = cos_d7
        F["cf_cnt_log"] = cnt_l; F["cf_cos_last"] = cos_last
        for nm in ("cf_cos_mean", "cf_cos_max", "cf_cos_d7"):  # slate-relative versions
            v = F[nm].reshape(-1, 10)
            F[nm + "_rel"] = (v - v.mean(1, keepdims=True)).ravel().astype(F32)
            F[nm + "_rk"] = (v.argsort(1).argsort(1) / 9).ravel().astype(F32)
        log(f"    co-click: {len(ck):,} item pairs ({time.time()-tc:.0f}s)")

    # --- SVD on user x item click matrix (clicks before c)
    X = sp.csr_matrix((np.ones(len(lk), F32) + np.log(lc), ((lk // NI), (lk % NI))), shape=(NU, NI))
    rn = np.asarray(X.sum(1)).ravel(); X = sp.diags(1 / np.power(np.maximum(rn, 1), SVD_ROW)) @ X
    cn = np.asarray(X.sum(0)).ravel(); X = X @ sp.diags(1 / np.power(np.maximum(cn, 1), SVD_COL))
    U_, s_, Vt_ = svds(X.astype(np.float64), k=K_SVD, random_state=0)
    Ue = (U_ * np.sqrt(s_)).astype(F32); Ve = (Vt_.T * np.sqrt(s_)).astype(F32)
    Vn = Ve / (np.linalg.norm(Ve, axis=1, keepdims=True) + 1e-9)
    F["svd_uv"] = np.einsum("ij,ij->i", Ue[u], Ve[it])
    wdec = DECAY ** np.arange(HL)[::-1]  # newest weight 1
    qv = np.zeros((len(evs), K_SVD), F32)
    for j in range(HL):
        h = H[:, j]; ok = h >= 0
        qv[ok] += wdec[j] * Vn[h[ok]]
    qn = qv / (np.linalg.norm(qv, axis=1, keepdims=True) + 1e-9)
    F["svd_hq_cos"] = np.einsum("ij,ij->i", qn[ev_local], Vn[it])
    F["svd_hq_dot"] = np.einsum("ij,ij->i", qv[ev_local], Ve[it])
    F["i_svd_norm"] = np.linalg.norm(Ve, axis=1)[it]
    mx = np.full(nR, -2, F32); mean = np.zeros(nR, F32)
    CH = 50000
    for s0 in range(0, nR, CH):
        sl = slice(s0, s0 + CH)
        hh = Hr[sl]; ok = hh >= 0
        sims = np.einsum("rkd,rd->rk", Vn[np.maximum(hh, 0)], Vn[it[sl]])
        sims = np.where(ok, sims, np.nan)
        with np.errstate(all="ignore"):
            mx[sl] = np.nan_to_num(np.nanmax(sims, 1), nan=-2)
            mean[sl] = np.nan_to_num(np.nanmean(sims, 1), nan=0)
    F["svd_max_cos"] = mx; F["svd_mean_cos"] = mean
    F["svd_last_cos"] = np.where(Hr[:, -1] >= 0, np.einsum("ij,ij->i", Vn[np.maximum(Hr[:, -1], 0)], Vn[it]), -2).astype(F32)
    # taste from the user's FULL click log before c (no drift was found, so more clicks = better estimate)
    ucnt = np.bincount(lu_, minlength=NU).astype(F32)[:, None]
    Qf = np.zeros((NU, K_SVD), F32); np.add.at(Qf, lu_, Vn[li_])
    Qfn = Qf / (np.linalg.norm(Qf, axis=1, keepdims=True) + 1e-9)
    F["svd_full_cos"] = np.einsum("ij,ij->i", Qfn[u], Vn[it])
    if USE_FT:
        Vf, bf = get_ft(c, Vn)
        Qt = np.zeros((NU, K_SVD), F32); np.add.at(Qt, lu_, Vf[li_]); Qt /= np.maximum(ucnt, 1)
        F["ft_full"] = np.einsum("ij,ij->i", Qt[u], Vf[it]) + bf[it, 0]
        okh = Hr >= 0
        qh = (Vf[np.maximum(Hr, 0)] * okh[:, :, None]).sum(1) / np.maximum(okh.sum(1, keepdims=True), 1)
        F["ft_hist"] = np.einsum("ij,ij->i", qh, Vf[it]) + bf[it, 0]
        F["ft_b"] = bf[it, 0]
        # Rocchio-style taste: clicks minus a share of shown-but-skipped items (train rows before c)
        msk = m & (T["r_click"] == 0)
        su_, si_ = T["r_user"][msk], T["r_item"][msk]
        scnt = np.bincount(su_, minlength=NU).astype(F32)[:, None]
        Qs = np.zeros_like(Qt); np.add.at(Qs, su_, Vf[si_]); Qs /= np.maximum(scnt, 1)
        qr = Qt - 0.8 * (scnt / (scnt + 50)) * Qs
        F["ft_roc"] = np.einsum("ij,ij->i", qr[u], Vf[it]) + bf[it, 0]
        F["ft_skip"] = np.einsum("ij,ij->i", Qs[u], Vf[it])
        if USE_LOO:
            # leave-one-out taste for repeat candidates: u fit on this item's own clicks inflates its taste,
            # swallowing the repeat bonus (fitted gamma 0.02 -> 0.55 with LOO). Decouple taste from repeat.
            uik_ = lu_.astype(np.int64) * NI + li_; ukk, ukc = np.unique(uik_, return_counts=True)
            qrow = u.astype(np.int64) * NI + it; pp = np.clip(np.searchsorted(ukk, qrow), 0, len(ukk) - 1)
            cuj = np.where(ukk[pp] == qrow, ukc[pp], 0).astype(F32)
            loo_sum = (Qt * ucnt)[u] - cuj[:, None] * Vf[it]
            loo_mean = loo_sum / np.maximum(ucnt[u] - cuj[:, None], 1)
            qr_loo = loo_mean - 0.8 * (scnt[u] / (scnt[u] + 50)) * Qs[u]
            F["ft_roc_loo"] = (np.einsum("ij,ij->i", qr_loo, Vf[it]) + bf[it, 0]).astype(F32)
            F["taste_inflation"] = (F["ft_roc"] - F["ft_roc_loo"]).astype(F32)
            F["is_repeat_cand"] = (cuj > 0).astype(F32)
            F["loo_plus_gamma"] = (np.einsum("ij,ij->i", qr_loo, Vf[it]) + bf[it, 0] + 0.545 * (cuj > 0)).astype(F32)
        Qsn = np.zeros((NU, K_SVD), F32); np.add.at(Qsn, su_, Vn[si_])
        Qsn /= np.maximum(scnt, 1)
        qrs = Qfn - 0.8 * (scnt / (scnt + 50)) * Qsn / (np.linalg.norm(Qf, axis=1, keepdims=True) / np.maximum(ucnt, 1) + 1e-9)
        F["svd_roc"] = np.einsum("ij,ij->i", qrs[u], Vn[it])
        if USE_SPH:
            # structure found in the data: item taste = unit vector in 8 dims (centred, top-8 PCs, equal length)
            Vc_ = Vf - Vf.mean(0)
            Wfull = np.linalg.svd(Vc_, full_matrices=False)[2]
            Wp = Wfull[:SPH_D]
            Vs = Vc_ @ Wp.T
            Vs = (Vs / (np.linalg.norm(Vs, axis=1, keepdims=True) + 1e-9) * 3.0).astype(F32)
            if USE_SPHFIT:
                # vectors fitted on the sphere against leave-one-event-out users (sphere_fit.py), same cutoff and config
                Vs = (np.load(f"{DATA}/sphfit_c{int(c)}_k{K_SVD}{SPHFIT_TAG}.npy") * 3.0).astype(F32)
            if USE_SPH2:
                # soft projection: sphere-8 plus the next 3 components at half weight (validated +0.0017 within-event)
                Vs2 = np.concatenate([Vs, (0.5 * (Vc_ @ Wfull[SPH_D:SPH_D + 3].T)).astype(F32)], 1)
                Q2a = np.zeros((NU, Vs2.shape[1]), F32); np.add.at(Q2a, lu_, Vs2[li_]); Q2a /= np.maximum(ucnt, 1)
                Q2b = np.zeros_like(Q2a); np.add.at(Q2b, su_, Vs2[si_]); Q2b /= np.maximum(scnt, 1)
                F["sph2_roc"] = np.einsum("ij,ij->i", (Q2a - 0.8 * (scnt / (scnt + 50)) * Q2b)[u], Vs2[it])
                F["sph2_full"] = np.einsum("ij,ij->i", Q2a[u], Vs2[it])
                del Q2a, Q2b
            Qa = np.zeros((NU, SPH_D), F32); np.add.at(Qa, lu_, Vs[li_]); Qa /= np.maximum(ucnt, 1)
            Qb = np.zeros((NU, SPH_D), F32); np.add.at(Qb, su_, Vs[si_]); Qb /= np.maximum(scnt, 1)
            qsr = Qa - 0.8 * (scnt / (scnt + 50)) * Qb
            F["sph_roc"] = np.einsum("ij,ij->i", qsr[u], Vs[it])
            F["sph_full"] = np.einsum("ij,ij->i", Qa[u], Vs[it])
            qsh = (Vs[np.maximum(Hr, 0)] * okh[:, :, None]).sum(1) / np.maximum(okh.sum(1, keepdims=True), 1)
            F["sph_hist"] = np.einsum("ij,ij->i", qsh, Vs[it])
            F["sph_qnorm"] = np.linalg.norm(qsr, axis=1)[u]
            if USE_POST:
                # Bayesian posterior predictive under u ~ uniform on the 8-sphere: E[exp(b u.v)] = c8(k)/c8(|k mu + b v|)
                from scipy.special import ive
                def log_cd(k):
                    k = np.maximum(k, 1e-6); return (SPH_D / 2 - 1) * np.log(k) - (np.log(ive(SPH_D / 2 - 1, k)) + k)
                Vu_ = Vs / 3.0
                Qs_sum = np.zeros((NU, SPH_D), F32); np.add.at(Qs_sum, lu_, Vu_[li_])
                Qk_sum = np.zeros((NU, SPH_D), F32); np.add.at(Qk_sum, su_, Vu_[si_])
                # item uncertainty: expected item vector shrinks by the vMF mean resultant length A8(2 x item clicks)
                icl_ = np.bincount(li_, minlength=NI).astype(np.float64)
                Ai = (ive(SPH_D / 2, np.maximum(2 * icl_, 1e-6)) / ive(SPH_D / 2 - 1, np.maximum(2 * icl_, 1e-6))).astype(F32)
                Vi_ = Vu_ * Ai[:, None] if POST_ITEM else Vu_
                for bt in (6.7, 10.0):
                    Mk = bt * (Qs_sum - 0.1 * Qk_sum); kap_ = np.linalg.norm(Mk, axis=1)
                    a_ = np.einsum("ij,ij->i", Mk[u], Vi_[it])
                    nb_ = np.linalg.norm(Vi_[it], axis=1)
                    k2_ = np.sqrt(np.maximum(kap_[u] ** 2 + (bt * nb_) ** 2 + 2 * bt * a_, 1e-12))
                    pp_ = (log_cd(kap_[u]) - log_cd(k2_)).astype(np.float64)
                    Zp = pp_.reshape(-1, 10); mxp = Zp.max(1, keepdims=True)
                    lsep = mxp + np.log(np.exp(Zp - mxp).sum(1, keepdims=True))
                    tag = f"post{int(bt)}"
                    F[tag] = pp_.astype(F32)
                    F[tag + "_evlse"] = np.repeat(lsep[:, 0], 10).astype(F32)
                    F[tag + "_p"] = (1 / (1 + np.exp(-(Zp - lsep)))).ravel().astype(F32)
                    c0_ = 3.9 if bt < 8 else 5.6
                    F[tag + "_pclick"] = (np.exp(Zp - mxp) / (np.exp(Zp - mxp).sum(1, keepdims=True) + np.exp(c0_ - mxp))).ravel().astype(F32)
                if POST_FIT:
                    # jointly fitted Bayesian choice model (MLE): beta 4.61, skip 0.029, item scale 2.55, repeat 0.167, no-click 2.77
                    bt, wsk, scl, gam, c0f = 4.61, 0.029, 2.55, 0.167, 2.77
                    Aif = (ive(SPH_D / 2, np.maximum(scl * icl_, 1e-6)) / ive(SPH_D / 2 - 1, np.maximum(scl * icl_, 1e-6))).astype(F32)
                    Vif = Vu_ * Aif[:, None]
                    Mk = bt * (Qs_sum - wsk * Qk_sum); kap_ = np.linalg.norm(Mk, axis=1)
                    if PSKIP:
                        # exact likelihood gradient: each skipped logged item pushes the user away by its predicted click prob
                        mtr = T["r_ts"] < c; ru_, ri_, rv_, ry_ = T["r_user"][mtr], T["r_item"][mtr], T["r_ev"][mtr], T["r_click"][mtr]
                        a0 = np.einsum("ij,ij->i", Mk[ru_], Vif[ri_]); nb0 = np.linalg.norm(Vif[ri_], axis=1)
                        z0 = log_cd(kap_[ru_]) - log_cd(np.sqrt(np.maximum(kap_[ru_] ** 2 + (bt * nb0) ** 2 + 2 * bt * a0, 1e-12)))
                        ez0 = np.exp(np.minimum(z0, 50)); den0 = np.bincount(rv_, weights=ez0, minlength=len(T["e_ts"])) + np.exp(c0f)
                        pk0 = (ez0 / den0[rv_]).astype(F32); sk = ry_ == 0
                        Qp_ = np.zeros_like(Qs_sum); np.add.at(Qp_, ru_[sk], Vu_[ri_[sk]] * pk0[sk, None])
                        Mk = bt * (Qs_sum - Qp_); kap_ = np.linalg.norm(Mk, axis=1)
                        del a0, nb0, z0, ez0, pk0
                    a_ = np.einsum("ij,ij->i", Mk[u], Vif[it]); nb_ = np.linalg.norm(Vif[it], axis=1)
                    k2_ = np.sqrt(np.maximum(kap_[u] ** 2 + (bt * nb_) ** 2 + 2 * bt * a_, 1e-12))
                    repf = (Hr == it[:, None]).any(1).astype(np.float64)
                    Zf = (log_cd(kap_[u]) - log_cd(k2_) + gam * repf).reshape(-1, 10); mxf = np.maximum(Zf.max(1, keepdims=True), c0f)
                    denf = np.exp(Zf - mxf).sum(1, keepdims=True) + np.exp(c0f - mxf)
                    F["postF"] = Zf.ravel().astype(F32)
                    F["postF_pclick"] = (np.exp(Zf - mxf) / denf).ravel().astype(F32)
                    F["postF_pany"] = np.repeat((1 - np.exp(c0f - mxf) / denf)[:, 0], 10).astype(F32)
                    if USE_MCIV:
                        # Monte-Carlo marginalize the user vector over its vMF posterior and average the ACTUAL
                        # multinomial probs (same draw across all 10 candidates) -> captures the shared-u convexity
                        # our independent candidate marginalization misses. mc_iv.py measured +0.0013 structural, but
                        # against plug-in u = mu, not against the per-candidate marginal (postF/postU) this complements.
                        Sm = int(os.environ.get("MC_S", 32)); rr = np.random.default_rng(0)
                        muU = Mk / np.maximum(kap_[:, None], 1e-9)
                        evu = u.reshape(-1, 10)[:, 0]; Cv2 = it.reshape(-1, 10); Rv2 = repf.reshape(-1, 10)
                        Vc2 = Vif[Cv2]; nv = len(evu); pa = np.zeros(nv); pw = np.zeros((nv, 10))
                        for s0 in range(0, nv, 4000):
                            sl = slice(s0, min(s0 + 4000, nv)); B = sl.stop - sl.start
                            mb = muU[evu[sl]]; ka = np.maximum(kap_[evu[sl]], 1e-6)
                            bb = (-2 * ka + np.sqrt(4 * ka * ka + (SPH_D - 1) ** 2)) / (SPH_D - 1)
                            x0 = (1 - bb) / (1 + bb); cc = ka * x0 + (SPH_D - 1) * np.log(1 - x0 * x0)
                            w = np.empty((Sm, B)); todo = np.ones((Sm, B), bool)
                            while todo.any():
                                zb = rr.beta((SPH_D - 1) / 2, (SPH_D - 1) / 2, (Sm, B)); ub = rr.random((Sm, B))
                                ww = (1 - (1 + bb) * zb) / (1 - (1 - bb) * zb)
                                acc = ka * ww + (SPH_D - 1) * np.log(1 - x0 * ww) - cc >= np.log(ub)
                                tk = acc & todo; w[tk] = ww[tk]; todo &= ~acc
                            gg = rr.standard_normal((Sm, B, SPH_D)); gg -= (gg * mb[None]).sum(-1, keepdims=True) * mb[None]
                            gg /= np.linalg.norm(gg, axis=-1, keepdims=True) + 1e-9
                            us = w[..., None] * mb[None] + np.sqrt(np.maximum(1 - w * w, 0))[..., None] * gg
                            flat = kap_[evu[sl]] <= 0  # no taste evidence: posterior is uniform, gg is already a unit draw
                            us[:, flat] = gg[:, flat]
                            zz = bt * np.einsum("sbd,bkd->sbk", us, Vc2[sl]) + gam * Rv2[sl][None]
                            mm = np.maximum(zz.max(2), c0f); ez = np.exp(zz - mm[..., None]); dn = ez.sum(2) + np.exp(c0f - mm)
                            pa[sl] = (1 - np.exp(c0f - mm) / dn).mean(0); pw[sl] = (ez / dn[..., None]).mean(0)
                        F["mc_pclick"] = pw.ravel().astype(F32); F["mc_pany"] = np.repeat(pa, 10).astype(F32)
                        del Vc2, pw
                    if USE_UCU:
                        # per-user no-click utility c_u: MAP (prior N(c0, 0.6^2)) under the exact slate likelihood of
                        # the user's logged events before c; Newton steps on the 1-D log posterior
                        mtr = T["r_ts"] < c; ru_, ri_, rv_, ry_ = T["r_user"][mtr], T["r_item"][mtr], T["r_ev"][mtr], T["r_click"][mtr]
                        hk_ = np.unique(np.repeat(np.arange(len(T["e_ts"])), np.diff(T["h_off"])).astype(np.int64) * NI + T["h_item"])
                        qk_ = rv_.astype(np.int64) * NI + ri_; ps_ = np.clip(np.searchsorted(hk_, qk_), 0, len(hk_) - 1)
                        repl_ = (hk_[ps_] == qk_).astype(np.float64)
                        a0 = np.einsum("ij,ij->i", Mk[ru_], Vif[ri_]); nb0 = np.linalg.norm(Vif[ri_], axis=1)
                        z0 = log_cd(kap_[ru_]) - log_cd(np.sqrt(np.maximum(kap_[ru_] ** 2 + (bt * nb0) ** 2 + 2 * bt * a0, 1e-12))) + gam * repl_
                        lS = np.log(np.bincount(rv_, weights=np.exp(np.minimum(z0, 50)), minlength=len(T["e_ts"])) + 1e-300)
                        evt = np.unique(rv_); eu_ = T["e_user"][evt]; lSe = lS[evt]
                        clk_ = np.bincount(rv_, weights=ry_, minlength=len(T["e_ts"]))[evt] > 0
                        cu = np.full(NU, c0f)
                        for _ in range(8):
                            pn = 1 / (1 + np.exp(lSe - cu[eu_]))
                            gr = np.bincount(eu_, weights=(~clk_) - pn, minlength=NU) - (cu - c0f) / 0.36
                            hs = np.bincount(eu_, weights=pn * (1 - pn), minlength=NU) + 1 / 0.36
                            cu = cu + gr / hs
                        cur = cu[u].reshape(-1, 10)[:, :1]
                        mxu = np.maximum(Zf.max(1, keepdims=True), cur); denu = np.exp(Zf - mxu).sum(1, keepdims=True) + np.exp(cur - mxu)
                        F["u_noclick_util"] = cu[u].astype(F32)
                        F["postU_pclick"] = (np.exp(Zf - mxu) / denu).ravel().astype(F32)
                        F["postU_pany"] = np.repeat((1 - np.exp(cur - mxu) / denu)[:, 0], 10).astype(F32)
                        if USE_BETAU:
                            # per-user taste SHARPNESS (choice temperature proxy): how decisively the user's past
                            # clicks beat the slate's alternatives. Split-half corr +0.10 vs +0.007 null => real
                            # heterogeneity our global-beta model ignores. Leak-free (events before c only).
                            nE = len(T["e_ts"]); ne_ev = np.bincount(rv_, minlength=nE)
                            zc = np.full(nE, np.nan); ch = ry_ == 1; zc[rv_[ch]] = z0[ch]
                            oth = (np.exp(np.minimum(lS, 50)) - np.exp(np.minimum(zc, 50))) / np.maximum(ne_ev - 1, 1)
                            sharp = zc - np.log(np.maximum(oth, 1e-12))
                            evc = np.where(~np.isnan(zc))[0]; us_ = T["e_user"][evc]; sv_ = sharp[evc]
                            cnt_ = np.bincount(us_, minlength=NU); gmean = float(np.nanmean(sv_))
                            u_sharp = (np.bincount(us_, weights=sv_, minlength=NU) + 5 * gmean) / (cnt_ + 5)
                            F["u_sharp"] = u_sharp[u].astype(F32)
                            F["u_sharp_n"] = np.log1p(cnt_[u]).astype(F32)
                            Zs = np.sort(Zf, 1)
                            F["ev_top1_top2"] = np.repeat(Zs[:, -1] - Zs[:, -2], 10).astype(F32)
                            pz = np.exp(Zf - Zf.max(1, keepdims=True)); pz /= pz.sum(1, keepdims=True)
                            F["ev_entropy"] = np.repeat(-(pz * np.log(pz + 1e-12)).sum(1), 10).astype(F32)
                            F["u_sharp_x_top1t2"] = (F["u_sharp"] * F["ev_top1_top2"]).astype(F32)
                            F["u_sharp_x_noclick"] = (F["u_sharp"] * F["u_noclick_util"]).astype(F32)
                        del a0, nb0, z0, lS
                    if USE_JOINT:
                        # exact joint user+item vMF predictive (Gegenbauer series, Monte Carlo verified), refitted params
                        from joint_vmf import log_joint
                        bj, sj, gj, cj = 4.71, 2.25, 0.322, 2.79
                        Mj = (bj / bt) * Mk; kj = np.linalg.norm(Mj, axis=1)
                        muj = Mj / np.maximum(kj[:, None], 1e-9)
                        tj = np.clip(np.einsum("ij,ij->i", muj[u], Vu_[it]), -1, 1)
                        Zj = (log_joint(bj, kj[u], sj * icl_[it], tj, n_terms=30) + gj * repf).reshape(-1, 10)
                        mxj = np.maximum(Zj.max(1, keepdims=True), cj); denj = np.exp(Zj - mxj).sum(1, keepdims=True) + np.exp(cj - mxj)
                        F["postJ"] = Zj.ravel().astype(F32)
                        F["postJ_pclick"] = (np.exp(Zj - mxj) / denj).ravel().astype(F32)
                        F["postJ_pany"] = np.repeat((1 - np.exp(cj - mxj) / denj)[:, 0], 10).astype(F32)
            if USE_OE:
                # user propensity relative to slate quality: observed clicked events / expected under a global choice model
                mt = T["r_ts"] < c
                sc_ = np.einsum("ij,ij->i", qsr[T["r_user"][mt]], Vs[T["r_item"][mt]]) * (10.85 / 9.0)
                evm = T["r_ev"][mt]
                lse_ev = np.log(np.bincount(evm, weights=np.exp(sc_), minlength=len(T["e_ts"])) + 1e-12)
                ev_ids = np.unique(evm)
                p_any = 1 / (1 + np.exp(3.71 - lse_ev[ev_ids]))
                ev_u = T["e_user"][ev_ids]
                ev_clk = np.bincount(evm, weights=T["r_click"][mt], minlength=len(T["e_ts"]))[ev_ids] > 0
                Eu = np.bincount(ev_u, weights=p_any, minlength=NU); Ou = np.bincount(ev_u, weights=ev_clk, minlength=NU)
                for k_ in (2.0, 5.0):
                    F[f"u_oe_k{int(k_)}"] = np.log((Ou[u] + k_) / (Eu[u] + k_)).astype(F32)
                F["u_exp_clicks"] = Eu[u].astype(F32)
            if USE_KAPPA:
                # von Mises-Fisher concentration of each user's clicks (sharp vs diffuse taste)
                Vu = Vs / 3.0
                Qu = np.zeros((NU, SPH_D), F32); np.add.at(Qu, lu_, Vu[li_])
                n_ = np.maximum(ucnt, 1); Rbar = (np.linalg.norm(Qu, axis=1, keepdims=True) / n_).clip(0, 0.999)
                Rbar = (Rbar * ucnt / (ucnt + 3)).astype(F32)  # shrink for users with few clicks
                kap = Rbar * (SPH_D - Rbar ** 2) / (1 - Rbar ** 2)
                qdir = qsr / (np.linalg.norm(qsr, axis=1, keepdims=True) + 1e-9)
                cosu = np.einsum("ij,ij->i", qdir[u], Vu[it])
                F["sph_kappa"] = kap[u, 0]
                F["sph_kcos"] = (kap[u, 0] * cosu).astype(F32)
                kc = F["sph_kcos"].reshape(-1, 10).astype(np.float64); mx_ = kc.max(1, keepdims=True)
                F["sph_kcos_evlse"] = np.repeat((mx_ + np.log(np.exp(kc - mx_).sum(1, keepdims=True)))[:, 0], 10).astype(F32)
                F["sph_kcos_evmax"] = np.repeat(mx_[:, 0], 10).astype(F32)
            del Qa, Qb, qsr, qsh
        del Qt, qh, Qs, Qsn
    # time-of-day affinity: user's history clicks per time bucket vs current bucket
    htb = ((HT % DAY) // (6 * 3600))
    cur_tb = D["e_tb"][evs][:, None]
    F["h_same_tb_frac"] = (((htb == cur_tb) & (H >= 0)).sum(1) / np.maximum(hlen, 1))[ev_local].astype(F32)

    # --- logistic MF with history tower, trained on impressions before c (mf.py)
    if USE_MF:
        M = get_mf(c)
        sc, dot = score_mf(M, u, it, Hr, use_hist=True)
        F["mf_score"] = sc.astype(F32); F["mf_dot"] = dot.astype(F32); F["mf_bi"] = M["bi"][it, 0]

    if USE_SLATE and USE_FT and USE_SPH:
        # Luka's SLATE=1 co-show columns (origin/claude-dev 1287591), "_tr" pair only: his "_all" pair also reads the
        # eval slates and this build's later slates, which our leak rule forbids. pool_cos_tr = candidate vs the mean
        # sphere vector of everything shown to the user before c; cooc_cos_tr = candidate vs the user's pre-c clicks in
        # a 16-dim spectral embedding of the item co-show graph of pre-c slates.
        Vu_ = Vs / (np.linalg.norm(Vs, axis=1, keepdims=True) + 1e-9)
        mt = T["r_ts"] < c
        su_s, si_s, se_s = T["r_user"][mt], T["r_item"][mt], T["r_ev"][mt]
        Pl = np.zeros((NU, Vu_.shape[1]), F32); np.add.at(Pl, su_s, Vu_[si_s])
        F["pool_cos_tr"] = np.einsum("ij,ij->i", (Pl / (np.linalg.norm(Pl, axis=1, keepdims=True) + 1e-9))[u], Vu_[it])
        gf = f"{DATA}/slateG_c{int(c)}_tr_n{len(se_s)}.npy"
        if os.path.exists(gf):
            G = np.load(gf)
        else:
            _, se_s = np.unique(se_s, return_inverse=True)
            Ms = sp.csr_matrix((np.ones(len(si_s), F32), (se_s, si_s)), shape=(se_s.max() + 1, NI)); Ms.data[:] = 1
            Cm = (Ms.T @ Ms).tocsr(); Cm.setdiag(0); Cm.eliminate_zeros(); del Ms
            dg = np.sqrt(np.maximum(np.asarray(Cm.sum(1)).ravel(), 1))
            _, s_, Vt_ = svds((sp.diags(1 / dg) @ Cm @ sp.diags(1 / dg)).astype(np.float64), k=16, random_state=0)
            del Cm
            G = Vt_.T * np.sqrt(s_); G = (G / (np.linalg.norm(G, axis=1, keepdims=True) + 1e-9)).astype(F32)
            np.save(gf, G)
        Qg = np.zeros((NU, 16), F32); np.add.at(Qg, lu_, G[li_])
        F["cooc_cos_tr"] = np.einsum("ij,ij->i", (Qg / (np.linalg.norm(Qg, axis=1, keepdims=True) + 1e-9))[u], G[it])
        for nm in ("pool_cos_tr", "cooc_cos_tr"):
            v = F[nm].reshape(-1, 10); F[nm + "_dmax"] = (v - v.max(1, keepdims=True)).ravel()
        del Pl, Qg

    # --- within-event relative features
    names = ["mf_dot", "mf_score"] if USE_MF else []
    names += ["svd_full_cos"] + (["ft_full", "ft_hist", "ft_roc", "svd_roc"] if USE_FT else [])
    names += ["sph_roc", "sph_full", "sph_hist"] if (USE_FT and USE_SPH) else []
    names += ["sph2_roc", "sph2_full"] if (USE_FT and USE_SPH and USE_SPH2) else []
    names += ["i_ctr", "i_ctr_2d", "i_lc_1d", "i_lc_7d", "svd_uv", "svd_hq_cos", "svd_max_cos",
             "tr_sum5", "in_hist_cnt", "itb_ctr", "ui_imp"]
    for nm in names:
        v = F[nm].reshape(-1, 10)
        F[nm + "_dmax"] = (v - v.max(1, keepdims=True)).ravel()
        F[nm + "_rk"] = v.argsort(1).argsort(1).ravel().astype(F32)
    # event-level slate quality: does this slate contain something the user likes? (drives click vs no-click)
    if EV_FEATS:
        for nm in ["svd_full_cos", "svd_hq_cos"] + (["ft_full", "ft_hist", "ft_roc"] if USE_FT else []) + (["sph_roc"] if (USE_FT and USE_SPH) else []):
            v = F[nm].reshape(-1, 10).astype(np.float64)
            mx_ = v.max(1, keepdims=True)
            F[nm + "_evmax"] = np.repeat(mx_[:, 0], 10).astype(F32)
            F[nm + "_evlse"] = np.repeat((mx_ + np.log(np.exp(v - mx_).sum(1, keepdims=True)))[:, 0], 10).astype(F32)
            F[nm + "_evmean"] = np.repeat(v.mean(1), 10).astype(F32)
    if USE_DTAG:
        # exposure tags: this item's history with this user (train rows before c only)
        mt = T["r_ts"] < c
        kk = T["r_user"][mt].astype(np.int64) * NI + T["r_item"][mt]; tt_ = T["r_ts"][mt]
        o_ = np.argsort(kk, kind="stable"); kk, tt_ = kk[o_], tt_[o_]
        uk_, st_ = np.unique(kk, return_index=True)
        last_ = np.maximum.reduceat(tt_, st_)
        qk = u * NI + it; p_ = np.clip(np.searchsorted(uk_, qk), 0, len(uk_) - 1); hit = uk_[p_] == qk
        F["ui_hrs_since_shown"] = np.where(hit, (t - last_[p_]) / 3600, 1e4).astype(F32)
        F["ui_shown_noclick"] = (F["ui_imp"] - F["ui_clk"]).astype(F32)
        F["ui_first_exposure"] = (~hit).astype(F32)
        ilast = np.full(NI, -1, np.int64); np.maximum.at(ilast, T["r_item"][mt], T["r_ts"][mt])
        F["i_hrs_since_shown"] = np.where(ilast[it] >= 0, (t - ilast[it]) / 3600, 1e4).astype(F32)
        F["ev_n_seen_before"] = np.repeat(hit.reshape(-1, 10).sum(1), 10).astype(F32)
        pool = np.bincount((uk_ // NI).astype(np.int64), minlength=NU).astype(F32)
        F["u_pool_size"] = pool[u]
    if USE_RATES:
        # cumulative counts grow with the cutoff (eval uses 7 days, training cutoffs fewer): express them per day
        d_tr = max((c - T0) / DAY, 0.5); d_log = max((c - L_ts[0]) / DAY, 0.5)
        for nm in ("i_imp", "i_clk", "u_imp", "u_clk", "ui_imp", "ui_clk"):
            if nm in F: F[nm] = (F[nm] / d_tr).astype(F32)
        for nm in ("i_lc_all", "u_lc_all", "i_nusers", "ui_lc", "u_exp_clicks"):
            if nm in F: F[nm] = (F[nm] / d_log).astype(F32)
    if NO_CAL:
        for nm in ("dow", "dt", "hour", "tb"):
            F.pop(nm, None)
    cols = list(F.keys())
    Xf = np.empty((nR, len(cols)), F32)
    for j, nm in enumerate(cols):
        Xf[:, j] = F[nm]
    del F
    y = D["r_click"][rows].astype(F32) if with_label else None
    log(f"  built c=day{(c-T0)/DAY:.2f}: {len(evs):,} events, {nR:,} rows, {len(cols)} feats ({time.time()-tt:.0f}s)")
    return Xf, y, rows, cols


USE_MF = os.environ.get("MF", "0") == "1"
USE_FT = os.environ.get("FT", "0") == "1"
EV_FEATS = os.environ.get("EV", "0") == "1"
USE_SPH = os.environ.get("SPH", "0") == "1"
USE_SLATE = env_on("SLATE")  # Luka's co-show slate columns, "_tr" pair only (see build())
SPH_D = int(os.environ.get("SPH_D", 8))
USE_KAPPA = os.environ.get("KAPPA", "0") == "1"
USE_SPH2 = os.environ.get("SPH2", "0") == "1"
USE_OE = os.environ.get("OE", "0") == "1"
USE_RATES = os.environ.get("RATES", "0") == "1"
NO_CAL = os.environ.get("NOCAL", "0") == "1"
USE_POST = os.environ.get("POST", "0") == "1"
POST_ITEM = os.environ.get("POST_ITEM", "0") == "1"
POST_FIT = os.environ.get("POST_FIT", "0") == "1"
BACKBONE = os.environ.get("BACKBONE", "0") == "1"
PSKIP = os.environ.get("PSKIP", "0") == "1"
USE_JOINT = os.environ.get("JOINT", "0") == "1"
USE_DTAG = os.environ.get("DTAG", "0") == "1"
USE_UCU = os.environ.get("UCU", "0") == "1"
USE_BETAU = os.environ.get("BETAU", "0") == "1"
USE_LOO = os.environ.get("LOO", "0") == "1"
USE_MCIV = os.environ.get("MCIV", "0") == "1"
BB_COL = os.environ.get("BB_COL", "postF_pclick")   # which structural probability the backbone starts from
STEP = int(float(os.environ.get("STEP_H", 24)) * 3600)  # spacing of training cutoffs
USE_COCLICK = env_on("COCLICK")  # item-item co-click cosines against the whole <=20-item history (+ decays, slate-relative)
TARGETS = os.environ.get("TARGETS", "first")  # "all": also train on every later event in [c, c + STEP), not only first ones
FT_EPOCHS = int(os.environ.get("FT_EPOCHS", 8))
FT_LOGW = float(os.environ.get("FT_LOGW", 0))  # >0: item fine-tune with all-other-clicks context + slate-less clicks (softmax_ft.finetune_log; B6, Luka's sf lineage)
USE_WARM = env_on("WARM")  # warm-up clicks as extra choice events in the fine-tune, on a sampled slate (issue #23 pt2)
WARM_W = float(os.environ.get("WARM_W", 1.0))   # loss weight of one warm-up pseudo-event
WARM_S = int(os.environ.get("WARM_S", 1))        # sampled slates per warm-up click
WARM_TILT = float(os.environ.get("WARM_TILT", 0.0))
WARM_EXPO = env_on("WARM_EXPO")  # Q19: warm-up companions from the user's pre-cutoff group mix (r5l_q19_sampler.py)
WARM_KAPPA = float(os.environ.get("WARM_KAPPA", 0.0))  # within-group exposure tilt of those companions
USE_SPHFIT = env_on("SPHFIT")  # replace the projected sphere vectors with sphere_fit.py's (issue #23 pt2, Stage 1)
SPHFIT_TAG = os.environ.get("SPHFIT_TAG", "_prod")
FT_SEED = int(os.environ.get("FT_SEED", 0))     # fine-tune batch order (and warm-up companion draws); 0 = the cached default  # companions ∝ imp_rate^(1 + tilt * user popularity level)


def warm_events(c, seed=0):
    """Pseudo-events for the warm-up clicks (before T0, so before every cutoff c).

    The warm-up slates are not logged, but slates are drawn from fixed item impression rates, so each warm-up click
    becomes a choice of the clicked item against 9 companions sampled by impression rate. Given a click, the MNL
    reduces to the softmax over the 10 candidates, the fine-tune's own loss. The history is the user's 20 other
    clicks before c nearest in time (taste is static, so order does not matter).
    """
    rng = np.random.default_rng(seed)
    pre = L_ts < c
    u, i, ts = L_u[pre], L_i[pre], L_ts[pre]
    o = np.lexsort((ts, u)); u, i, ts = u[o], i[o], ts[o]
    tgt = np.flatnonzero(ts < T0)
    H = np.full((len(tgt), HL), -1, np.int32)
    k = 0
    for d in [x for j in range(1, HL // 2 + 1) for x in (-j, j)]:  # nearest first, alternating sides
        src = tgt + d
        ok = (src >= 0) & (src < len(u))
        ok[ok] &= u[src[ok]] == u[tgt[ok]]
        H[ok, k] = i[src[ok]]
        k += 1
    imp = np.bincount(np.r_[T["r_item"], E["r_item"]], minlength=NI).astype(np.float64)  # label-free exposure rates
    if WARM_TILT:
        # users who click popular items get popular slates; tilt the companion draw by the user's own level
        li_ = np.log(imp + 1); lvl = np.bincount(u, weights=li_[i], minlength=NU) / np.maximum(np.bincount(u, minlength=NU), 1)
        z = (lvl - lvl[lvl > 0].mean()) / (lvl[lvl > 0].std() + 1e-9)
    cands, hists = [], []
    for s in range(WARM_S):
        if WARM_TILT:
            # 8 popularity-level groups, one sampling distribution each
            g = np.clip(np.digitize(z[u[tgt]], np.linspace(-1.5, 1.5, 7)), 0, 7)
            C = np.empty((len(tgt), 9), np.int64)
            for gi in range(8):
                m = g == gi
                if m.any():
                    zc = -1.5 + (gi - 0.5) * 0.5
                    w = imp ** (1 + WARM_TILT * zc); w /= w.sum()
                    C[m] = rng.choice(NI, size=(m.sum(), 9), p=w)
        elif WARM_EXPO:
            # Q19: the generator's two-level sampler (group g ~ pi_u, then an item by imp rate tilted by
            # exp(kappa * e_u . f_i)); basis, groups, pi_u and e_u from impressions before c only
            from r5l_q19_sampler import expo_setup, draw_companions
            if s == 0:
                _xs = expo_setup(T, E, c)
            C = draw_companions(_xs, u[tgt], WARM_KAPPA, rng)
        else:
            C = rng.choice(NI, size=(len(tgt), 9), p=imp / imp.sum())
        cands.append(np.c_[i[tgt], C]); hists.append(H)
    log(f"    warm-up pseudo-events: {len(tgt):,} clicks x {WARM_S} slates, weight {WARM_W}")
    return np.concatenate(cands).astype(np.int32), np.concatenate(hists)


def get_ft(c, Vn):
    """Softmax fine-tuned item vectors (softmax_ft.py) from clicked train events before c, cached."""
    global _ALLH
    if _FT_OVERRIDE is not None:   # B1 hook: vectors chosen by _build_b1 for this (sub)frame
        return _FT_OVERRIDE
    if FT_LOGW > 0:   # Luka's lineage (origin/claude-dev); WARM/FT_SEED do not apply to it
        path = f"{DATA}/ft_c{int(c)}_k{K_SVD}_r{SVD_ROW}_c{SVD_COL}_e{FT_EPOCHS}_lw{FT_LOGW:g}.npz"
        if os.path.exists(path):
            z = np.load(path); return z["V"], z["b"]
        return get_ft_log(c, Vn, path)
    tag = (f"_w{WARM_W:g}s{WARM_S}t{WARM_TILT:g}" if USE_WARM else "") + (f"x{WARM_KAPPA:g}" if USE_WARM and WARM_EXPO else "") \
        + (f"_seed{FT_SEED}" if FT_SEED else "")
    path = f"{DATA}/ft_c{int(c)}_k{K_SVD}_r{SVD_ROW}_c{SVD_COL}_e{FT_EPOCHS}{tag}.npz"
    if os.path.exists(path):
        z = np.load(path); return z["V"], z["b"]
    if _ALLH is None:
        _ALLH, _, _ = padded_hist(T, np.arange(len(T["e_ts"])))
    o = np.argsort(T["r_ev"], kind="stable")
    items_by_ev = T["r_item"][o].reshape(-1, 10); y_by_ev = T["r_click"][o].reshape(-1, 10)
    tr = np.where((T["e_ts"] < c) & (y_by_ev.max(1) == 1))[0]
    cand, cpos, Hev, wt = items_by_ev[tr], y_by_ev[tr].argmax(1), _ALLH[tr], None
    if USE_WARM:
        Cw, Hw = warm_events(c, seed=FT_SEED)
        cand = np.concatenate([cand, Cw]); Hev = np.concatenate([Hev, Hw])
        cpos = np.concatenate([cpos, np.zeros(len(Cw), cpos.dtype)])  # clicked item first; the softmax ignores order
        wt = np.r_[np.ones(len(tr), F32), np.full(len(Cw), WARM_W / WARM_S, F32)]
    V, b = finetune(Vn, cand, cpos, Hev, epochs=FT_EPOCHS, log=log, wt=wt, seed=FT_SEED)
    np.savez(path, V=V, b=b)
    return V, b
_ALLH = None


# ---------------------------------------------------------------- B1 pre-test hook (loop-magpie, BIGSTEP.md §2 B1)
# Off by default: with FT_OOF and FT_VALSWAP unset, build() never calls _build_b1 and nothing changes.
#   FT_OOF=mg_oof   training frames (D is T, c < split end) get the item vectors of the out-of-fold fit at the split end
#                   (mg_b1_oof_ft.py: {DATA}/{FT_OOF}{f}_c{split}_k..npz) that EXCLUDES their own event's fold; user-side
#                   inputs (click log, skips, history) stay as of c. The split-end frame (val) / eval frame: normal path.
#   FT_VALSWAP=<c'> the split-end val frame uses the plain ft file of the earlier cutoff c' (sanity row only).
# RULE FLAG: with FT_OOF, training rows use labels AFTER their own cutoff (other events before the split end; never the
# row's own event, never val/eval labels). That crosses the team's self-imposed leak rule for training rows. Pre-test
# measurement only; final mode refuses FT_OOF unless B1_LUKA_OK=1 (Luka's explicit OK).
FT_OOF = os.environ.get("FT_OOF", "")
FT_VALSWAP = int(os.environ.get("FT_VALSWAP", 0))
_FT_OVERRIDE = None   # (V, b) returned by get_ft while set
_B1_INNER = False     # True inside _build_b1's own build() calls (no re-dispatch)
_SPLIT_END = None     # set by main(): val split end (val mode) or CUT (final); None when pipeline is imported
_B1_Z = None


def _b1_folds():
    """The FT_OOF fold files (cached): V, b, ev_fold (fold of every train event before the split end, -1 after)."""
    global _B1_Z
    if _B1_Z is None:
        nf = int(os.environ.get("FT_OOF_NFOLD", 5)); Z = []
        for f in range(nf):
            p = f"{DATA}/{FT_OOF}{f}_c{int(_SPLIT_END)}_k{K_SVD}_r{SVD_ROW}_c{SVD_COL}_e{FT_EPOCHS}.npz"
            z = dict(np.load(p))
            assert int(z["fold"]) == f and int(z["nfold"]) == nf and int(z["cut"]) == int(_SPLIT_END), p
            assert z["V"].shape == (NI, K_SVD) and len(z["ev_fold"]) == len(T["e_ts"]), p
            if f:
                assert np.array_equal(z["ev_fold"], Z[0]["ev_fold"]) and str(z["mode"]) == str(Z[0]["mode"]), p
            Z.append(z)
        log(f"B1 FT_OOF={FT_OOF}: {nf} {Z[0]['mode']}-fold item fits at c={int(_SPLIT_END)} for the training frames. "
            "RULE FLAG: training rows use labels after their own cutoff (never their own event's fold, never val/eval "
            "labels); crosses the team's leak rule for training rows; measurement only, no final without Luka's OK")
        _B1_Z = Z
    return _B1_Z


def _build_b1(c, D, evs, with_label):
    """build() for the B1 hook: split evs by OOF fold, build each part with that fold's vectors, merge back into the
    normal path's row order (asserted). Frames the hook does not touch go through the normal path unchanged."""
    global _FT_OVERRIDE, _B1_INNER
    assert FT_LOGW == 0 and not USE_WARM and FT_SEED == 0 and not USE_SPHFIT, "B1 hook: plain fine-tune, no SPHFIT"
    evs = np.sort(evs)
    if FT_OOF and D is T and c < _SPLIT_END:
        Z = _b1_folds(); fo = Z[0]["ev_fold"][evs]
        assert (fo >= 0).all() and (T["e_ts"][evs] < _SPLIT_END).all(), "B1: a training event outside the OOF folds"
        parts = [(evs[fo == f], (Z[f]["V"], Z[f]["b"])) for f in range(len(Z)) if (fo == f).any()]
        log(f"  B1 OOF frame c=day{(c-T0)/DAY:.2f}: events per fold {[len(p[0]) for p in parts]}")
    elif FT_VALSWAP and D is T and c == _SPLIT_END:
        assert FT_VALSWAP < c
        z = np.load(f"{DATA}/ft_c{int(FT_VALSWAP)}_k{K_SVD}_r{SVD_ROW}_c{SVD_COL}_e{FT_EPOCHS}.npz")
        parts = [(evs, (z["V"], z["b"]))]
        log(f"  B1 sanity: split-end frame with the ft vectors of c={FT_VALSWAP}")
    else:
        parts = [(evs, None)]
    out = []
    try:
        _B1_INNER = True
        for ef, ov in parts:
            _FT_OVERRIDE = ov
            out.append(build(c, D, ef, with_label))
    finally:
        _B1_INNER = False; _FT_OVERRIDE = None
    if len(out) == 1:
        return out[0]
    cols = out[0][3]
    assert all(o[3] == cols for o in out)
    rows = np.concatenate([o[2] for o in out]); o_ = np.argsort(D["r_ev"][rows], kind="stable")
    X = np.concatenate([o[0] for o in out])[o_]; rows = rows[o_]
    y = np.concatenate([o[1] for o in out])[o_] if with_label else None
    sel = np.zeros(len(D["e_ts"]), bool); sel[evs] = True
    ref = np.where(sel[D["r_ev"]])[0]; ref = ref[np.argsort(D["r_ev"][ref], kind="stable")]
    assert np.array_equal(rows, ref), "B1: merged rows differ from the normal path's order"
    return X, y, rows, cols


def get_ft_log(c, Vn, path):
    """get_ft() with softmax_ft.finetune_log: context = all other clicks before c, plus the slate-less logged clicks."""
    import scipy.sparse as sp
    k = np.searchsorted(L_ts, c)
    cu, ci = L_u[:k].astype(np.int64), L_i[:k].astype(np.int64)
    A = sp.csr_matrix((np.ones(k, F32), (cu, ci)), shape=(NU, NI)); A.sum_duplicates()
    nclk = np.asarray(A.sum(1)).ravel()
    o = np.argsort(T["r_ev"], kind="stable")
    items_by_ev = T["r_item"][o].reshape(-1, 10); y_by_ev = T["r_click"][o].reshape(-1, 10)
    tr = np.where((T["e_ts"] < c) & (y_by_ev.max(1) == 1))[0]
    tr = tr[nclk[T["e_user"][tr]] >= 2]
    m = (T["r_click"] == 1) & (T["r_ts"] < c)
    skey = np.unique((T["r_user"][m].astype(np.int64) * NI + T["r_item"][m]) * 100000 + (T["r_ts"][m] // 60) % 100000)
    lkey = (cu * NI + ci) * 100000 + (L_ts[:k] // 60) % 100000
    lm = ~np.isin(lkey, skey) & (nclk[cu] >= 2)
    imp = np.bincount(T["r_item"][T["r_ts"] < c], minlength=NI).astype(np.float64)
    log(f"  log-ft c={int(c)}: {len(tr):,} slate examples, {lm.sum():,} click-log examples (weight {FT_LOGW:g})")
    V, b = finetune_log(Vn, items_by_ev[tr], y_by_ev[tr].argmax(1), T["e_user"][tr], A, cu[lm], ci[lm],
                        np.cumsum(imp) / imp.sum(), logw=FT_LOGW, epochs=FT_EPOCHS, log=log)
    np.savez(path, V=V, b=b)
    return V, b


def get_mf(c):
    global _ALLH
    c = T0 + ((c - T0) // DAY) * DAY  # half-day cutoffs reuse the previous midnight's MF (no leakage)
    path = f"{DATA}/mf_c{int(c)}.npz"
    if os.path.exists(path):
        return dict(np.load(path))
    if _ALLH is None:
        _ALLH, _, _ = padded_hist(T, np.arange(len(T["e_ts"])))
    m = T["r_ts"] < c
    M = train_mf(T["r_user"][m], T["r_item"][m], T["r_click"][m].astype(F32), T["r_ev"][m], _ALLH, NU, NI,
                 dim=12, epochs=6, lr=0.03, reg=0.002, use_hist=True, use_user=False, log=log)
    np.savez(path, **M)
    return M


def first_events(c, end):
    """Index of each user's first train event in [c, end)."""
    m = np.where((T["e_ts"] >= c) & (T["e_ts"] < end))[0]  # events are time-sorted
    _, first = np.unique(T["e_user"][m], return_index=True)
    return m[first]


def train_events(c, end):
    """Training targets for cutoff c: each user's first event in [c, end) (the eval setup); with TARGETS=all also
    every other event in [c, min(c + STEP, end)), whose features are still as of c plus their own history."""
    f = first_events(c, end)
    if TARGETS != "all":
        return f
    w = np.where((T["e_ts"] >= c) & (T["e_ts"] < min(c + STEP, end)))[0]
    return np.union1d(f, w)


# ---------------------------------------------------------------- starter baseline (vectorized)
def starter_scores(c, D, rows):
    """Re-implementation of starter_solution.py with data before c (item/user CTR + co-click cosine)."""
    m = T["r_ts"] < c
    Ti, Tu, Ty = T["r_item"][m], T["r_user"][m], T["r_click"][m].astype(float)
    g = Ty.mean(); K = 50
    ictr = (np.bincount(Ti, Ty, NI) + K * g) / (np.bincount(Ti, minlength=NI) + K)
    uctr = (np.bincount(Tu, Ty, NU) + K * g) / (np.bincount(Tu, minlength=NU) + K)
    lg = lambda p: np.log(p / (1 - p))
    k = np.searchsorted(L_ts, c)
    X = sp.csr_matrix((np.ones(k), (L_u[:k], L_i[:k])), shape=(NU, NI)); X.data[:] = 1
    X.sum_duplicates(); X.data[:] = 1
    pop = np.sqrt(np.asarray(X.sum(0)).ravel())
    evs = np.unique(D["r_ev"][rows])
    H, _, _ = padded_hist(D, evs)
    out = np.zeros(len(rows))
    XT = X.T.tocsr()
    ev_local = np.searchsorted(evs, D["r_ev"][rows])
    for s0 in range(0, len(evs), 2000):
        e = np.arange(s0, min(s0 + 2000, len(evs)))
        hh = H[e]; ok = hh >= 0
        hm = sp.csr_matrix((1 / np.maximum(pop[hh[ok]], 1e-9), (np.repeat(np.arange(len(e)), ok.sum(1)), hh[ok])), shape=(len(e), NI))
        G = (hm @ X.T).tocsr()  # events x users
        rsel = np.where((ev_local >= s0) & (ev_local < s0 + len(e)))[0]
        Gi = G[ev_local[rsel] - s0]
        Xi = XT[D["r_item"][rows][rsel]]
        out[rsel] = np.asarray(Gi.multiply(Xi).sum(1)).ravel() / np.maximum(pop[D["r_item"][rows][rsel]], 1e-9)
    ri, ru = D["r_item"][rows], D["r_user"][rows]
    return lg(ictr[ri]) + lg(uctr[ru]) - lg(g) + 25 * out


PARAMS = dict(objective="binary", learning_rate=0.03, num_leaves=127, min_data_in_leaf=200,
              feature_fraction=0.7, bagging_fraction=0.8, bagging_freq=1, lambda_l2=10,
              metric="auc", verbose=-1, num_threads=N_THREADS)


# GBDT bag (BAG=1): rank-average of these configs x NSEED seeds; BAG_EXTRA=1 uses all four
BAG_CFGS = [dict(num_leaves=31, min_data_in_leaf=1000, feature_fraction=0.4, learning_rate=0.03, n=1500),
            dict(num_leaves=63, min_data_in_leaf=500, feature_fraction=0.5, learning_rate=0.02, n=1200),
            dict(num_leaves=15, min_data_in_leaf=3000, feature_fraction=0.5, learning_rate=0.02, n=1500),
            dict(num_leaves=31, min_data_in_leaf=2000, feature_fraction=0.35, learning_rate=0.02, lambda_l2=30, n=1800)]


def backbone(X, cols):
    """BACKBONE=1: logit of the structural choice probability BB_COL, used as init_score so the trees learn
    residuals on top of it; None otherwise."""
    if not BACKBONE:
        return None
    p = np.clip(X[:, cols.index(BB_COL)], 1e-7, 1 - 1e-7)
    return np.log(p / (1 - p)).astype(np.float64)


def extra_bag_cfgs():
    """BAG_CFGS=path.json adds configs to the bag: a config dict, a list of them, or hpo.py's output (its "best").
    Every config carries its round count "n"."""
    path = os.environ.get("BAG_CFGS")
    if not path:
        return []
    import json
    with open(path) as f:
        z = json.load(f)
    if isinstance(z, dict) and "best" in z:
        z = z["best"]
        assert z is not None, f"{path}: no HPO trial beat the baseline, nothing to add"
    cfgs = [z] if isinstance(z, dict) else list(z)
    for cf in cfgs:
        assert "n" in cf, f"{path}: bag config {cf} needs its round count 'n'"
    log(f"  {len(cfgs)} extra bag config(s) from {path}")
    return cfgs


def fit_bag(dtr, X, init, rounds_scale):
    """Rank-averaged GBDT bag scored on X (dtr carries the backbone init_score, init is X's); values in (0, 1]."""
    from scipy.stats import rankdata
    cfgs = (BAG_CFGS if os.environ.get("BAG_EXTRA") == "1" else BAG_CFGS[:2]) + extra_bag_cfgs()
    s0 = int(os.environ.get("PIPE_SEED", 0)) * 100
    nseed = int(os.environ.get("NSEED", 2))
    rk = np.zeros(len(X))
    for cf in cfgs:
        cf = dict(cf); n = int(cf.pop("n") * rounds_scale)
        for seed in range(s0 + 1, s0 + 1 + nseed):
            prm = dict(dict(objective="binary", bagging_fraction=0.8, bagging_freq=1, lambda_l2=10, verbose=-1,
                            num_threads=N_THREADS, seed=seed), **cf)
            mdl = lgb.train(prm, dtr, n)
            rk += rankdata(mdl.predict(X, raw_score=True) + (0 if init is None else init))
            log(f"  bag model done: {cf} seed {seed}, {n} rounds")
    return rk / rk.max()


def final_iters():
    """Boosting rounds for a single-model final: best iteration of the last val run (or $BEST_ITER) + 10%."""
    path = os.environ.get("BEST_ITER")
    if path is None and not os.path.exists("best_iter.txt"):
        log("no best_iter.txt from a val run: using 1000 rounds (+10%)")
        return 1100
    path = path or "best_iter.txt"
    if not os.path.exists(path):
        sys.exit(f"BEST_ITER={path} does not exist")
    n = int(open(path).read())
    log(f"rounds from {path}: {n} (+10% -> {int(n * 1.1)})")
    return int(n * 1.1)


def main(mode):
    global _SPLIT_END
    if FT_OOF and mode != "val" and os.environ.get("B1_LUKA_OK") != "1":
        sys.exit("FT_OOF (B1) in final mode crosses the team's leak rule for training rows: needs Luka's explicit OK")
    if mode != "val" and not env_on("BAG"):
        n_it = final_iters()  # resolve before the slow feature build, so a bad path fails fast
    if mode == "val":
        vd = int(os.environ.get("VAL_DAY", 6))  # validation cutoff day; targets = first events in [vd, 7)
        end = T0 + vd * DAY
        tr_cuts = [T0 + d * STEP for d in range(int(DAY / STEP), int(vd * DAY / STEP))]
        va_evs = first_events(end, T0 + 7 * DAY)
    else:
        end = CUT
        tr_cuts = [T0 + d * STEP for d in range(int(DAY / STEP), int(7 * DAY / STEP))]
    _SPLIT_END = int(end)   # B1 hook only (FT_OOF / FT_VALSWAP); unused otherwise
    Xs, ys, Rs = [], [], []
    for c in tr_cuts:
        X, y, r_, cols = build(c, T, train_events(c, end), True)
        Xs.append(X); ys.append(y); Rs.append(r_)
    Xtr = np.concatenate(Xs); ytr = np.concatenate(ys); Rtr = np.concatenate(Rs); del Xs, ys, Rs
    log(f"train matrix {Xtr.shape}, ctr {ytr.mean():.4f}")
    if env_on("CACHE_X"):
        pre = os.environ.get("CACHE_PRE", "") if mode == "val" else "final_"
        np.save(f"{DATA}/{pre}Xtr.npy", Xtr); np.save(f"{DATA}/{pre}ytr.npy", ytr); np.save(f"{DATA}/{pre}Rtr.npy", Rtr)
        for cpath in (f"{DATA}/cols.txt", f"{DATA}/{pre}cols.txt"):  # per-cache column list so caches never mismatch
            with open(cpath, "w") as f:
                f.write("\n".join(cols))
    dtr = lgb.Dataset(Xtr, ytr, feature_name=cols, free_raw_data=False, params={"feature_pre_filter": False})
    init_tr = backbone(Xtr, cols)
    if init_tr is not None:
        dtr.set_init_score(init_tr)
        log(f"  backbone: init_score = logit({BB_COL})")

    if mode == "val":
        Xva, yva, rows, _ = build(end, T, va_evs, True)
        if env_on("CACHE_X"):
            pre = os.environ.get("CACHE_PRE", "")
            np.save(f"{DATA}/{pre}Xva.npy", Xva); np.save(f"{DATA}/{pre}yva.npy", yva); np.save(f"{DATA}/{pre}Rva.npy", rows)
        base = starter_scores(end, T, rows)
        log(f"VAL starter-solution AUC: {roc_auc_score(yva, base):.5f}")
        for nm in ("i_ctr", "i_lc_1d", "svd_hq_cos", "svd_uv", "in_hist_cnt", "tr_sum5"):
            log(f"  single-feature AUC {nm}: {roc_auc_score(yva, Xva[:, cols.index(nm)]):.4f}")
        init_va = backbone(Xva, cols)
        dva = lgb.Dataset(Xva, yva, reference=dtr, init_score=init_va)
        bst = lgb.train(PARAMS, dtr, 3000, valid_sets=[dva],
                        callbacks=[lgb.early_stopping(150), lgb.log_evaluation(100)])
        if init_va is None:
            p = bst.predict(Xva, num_iteration=bst.best_iteration)
        else:
            p = 1 / (1 + np.exp(-(bst.predict(Xva, num_iteration=bst.best_iteration, raw_score=True) + init_va)))
        if env_on("CACHE_X"):
            np.save(f"{DATA}/{os.environ.get('CACHE_PRE', '')}pva_lgb.npy", p)
        log(f"VAL LightGBM AUC: {roc_auc_score(yva, p):.5f} at {bst.best_iteration} iters")
        if env_on("BAG"):
            # the model final actually ships (same configs, seeds and backbone; final trains 10% longer)
            pb = fit_bag(dtr, Xva, init_va, 1.0)
            if env_on("CACHE_X"):
                np.save(f"{DATA}/{os.environ.get('CACHE_PRE', '')}pva_bag.npy", pb)
            log(f"VAL bag AUC: {roc_auc_score(yva, pb):.5f}")
        np.savez(f"valpred_{os.environ.get('CACHE_PRE', '')}k{K_SVD}_r{SVD_ROW}_c{SVD_COL}{'_mf' if USE_MF else ''}{'_ft' if USE_FT else ''}{'_ev' if EV_FEATS else ''}{'_sph' if USE_SPH else ''}.npz", p=p, y=yva, rows=rows)
        imp = bst.feature_importance("gain"); o = np.argsort(-imp)
        for j in o[:30]:
            log(f"   {cols[j]:22s} {imp[j]/imp.sum():.3f}")
        with open("best_iter.txt", "w") as f:
            f.write(str(bst.best_iteration))
    else:
        Xev, _, rows, _ = build(CUT, E, np.arange(len(E["e_ts"])), False)
        if env_on("CACHE_X"):
            np.save(f"{DATA}/final_Xev.npy", Xev); np.save(f"{DATA}/final_Rev.npy", rows)
            # Q31 guard: final-mode scripts assert the K of the shared final cache (it is rebuilt per K)
            flags = " ".join(f"{k}={os.environ[k]}" for k in sorted(os.environ) if k in (
                "PSKIP", "BACKBONE", "BB_COL", "UCU", "JOINT", "POST_FIT", "POST_ITEM", "POST", "RATES", "NOCAL", "OE",
                "KAPPA", "SPH", "MF", "FT", "EV", "WARM", "WARM_W", "TARGETS", "SPHFIT"))
            with open(f"{DATA}/final_meta.txt", "w") as f:
                f.write(f"K_SVD={K_SVD}\n{flags}\n")
            if env_on("CACHE_ONLY"):
                return
        init_ev = backbone(Xev, cols)
        if env_on("BAG"):
            # rank-average of 2 tuned configs x 2 seeds (validated: 0.8232 vs 0.8226 single model)
            p = fit_bag(dtr, Xev, init_ev, 1.1)
        else:
            bst = lgb.train(PARAMS, dtr, n_it)
            bst.save_model("model.txt")
            if init_ev is None:
                p = bst.predict(Xev)
            else:
                p = 1 / (1 + np.exp(-(bst.predict(Xev, raw_score=True) + init_ev)))
        rowid = E["r_rowid"][rows]
        assert len(rowid) == len(E["r_rowid"]) and len(np.unique(rowid)) == len(rowid)
        assert np.isfinite(p).all() and (p >= 0).all() and (p <= 1).all()
        if os.environ.get("PRED_OUT"):  # raw eval predictions aligned with final_Rev.npy (level-1 input for l2stack.py)
            np.save(os.environ["PRED_OUT"], p)
        with open("submission.csv", "w", encoding="utf-8", newline="") as f:
            f.write("rowid,predicted_probability\n")
            for r, v in zip(rowid, p):
                f.write(f"{r},{v:.6g}\n")
        log(f"wrote submission.csv ({len(rowid):,} rows), mean pred {p.mean():.4f}")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "val")
