#!/usr/bin/env python3
"""Q26: heavy-user taste-structure features (h_len 20 and >= 50 pre-cutoff impressions), VAL_DAY=4.

All inputs are strictly before the cutoff c (clicks from the click log, slates from train events with e_ts < c).
Item geometry: the production 8-sphere vectors (sphfit k14 prod, unit rows) and the ft k14 vectors (unit rows).
Families (prefix = arm name used by r5l_q26_resid.py):
  disp_  dispersion of the user's clicks on the sphere (resultant length R, mean pairwise cos), n clicks
  last_  last-10 / last-3 click taste cos, minus the all-click taste cos
  kern_  kernel-density taste: log mean exp(k (cos - 1)) over clicks, k in {4, 12}; max cos; top-3 mean cos
  mix_   spherical 2-means over clicks: max cos to a centroid, weighted soft-max, minor-weight, centroid separation
  skip_  skip (shown, not clicked) evidence: cos to the mean skip vector, skip kernel, max cos to recent skips
  beta_  per-user taste sharpness beta_u: cross-fitted (odd/even slates) 1-parameter conditional logit, MAP-shrunk
  mnl_   per-user 8-d conditional-logit taste vector on own slates, MAP with prior N(beta0 * q_roc, s^2 I)
Every per-row column also gets an event dmax version (value - max over the 10 candidates).
Output: data/r5l_q26_va.npz (rows of pt2tsf20_Rva; NaN outside the heavy segment) + 'heavy' mask.
"""
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from r5l_q8_feats import click_log  # noqa: E402
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "docs", "R5_LOOP", "diag"))
from r6_common import mem  # noqa: E402

DAY, T0 = 86400, 1737331200
NU, NI = 54456, 50000
F32 = np.float32
t0 = time.time()
log = lambda *a: print(f"[{time.time() - t0:5.0f}s]", *a, flush=True)
unit = lambda A: A / (np.linalg.norm(A, axis=-1, keepdims=True) + 1e-9)


def ragged(keys_sorted):
    """keys sorted -> (unique keys, start offsets, counts)."""
    uk, st, cn = np.unique(keys_sorted, return_index=True, return_counts=True)
    return uk, st, cn


def lse_rows(Z, seg, n):
    """log-sum-exp of Z over segments seg (int ids 0..n-1)."""
    mx = np.full(n, -np.inf); np.maximum.at(mx, seg, Z)
    s = np.bincount(seg, np.exp(Z - mx[seg]), minlength=n)
    return mx + np.log(s)


def main():
    vd = int(os.environ.get("VAL_DAY", 4)); c = T0 + vd * DAY
    T = dict(np.load("data/train.npz")); E = dict(np.load("data/eval.npz"))
    R = np.load("data/pt2tsf20_Rva.npy")
    u_row = T["r_user"][R].astype(np.int64); it_row = T["r_item"][R].astype(np.int64)
    eu, ets = T["e_user"].astype(np.int64), T["e_ts"].astype(np.int64)
    X = np.load("data/pt2tsf20_Xva.npy", mmap_mode="r"); cols = open("data/pt2tsf20_cols.txt").read().split()
    hl_ev = np.asarray(X[::10, cols.index("h_len")])
    pe = np.flatnonzero(ets < c)
    nimp = np.bincount(eu[pe], minlength=NU) * 10
    u_ev = u_row[::10]
    heavy_ev = (hl_ev == 20) & (nimp[u_ev] >= 50)
    heavy = np.repeat(heavy_ev, 10)
    HU = np.zeros(NU, bool); HU[u_ev[heavy_ev]] = True
    log(f"heavy events {heavy_ev.sum()} of {len(heavy_ev)}")

    S = unit(np.load(f"data/sphfit_c{c}_k14_prod.npy").astype(np.float64))
    ftf = np.load(f"data/ft_c{c}_k14_r0.4_c0.35_e8_w0.5s1t0.npz"); Fv = unit(ftf["V"].astype(np.float64))
    geo = {"s": S, "f": Fv}

    # ---- clicks (pre-cutoff, heavy users), sorted by (user, time)
    lu, li, lt = click_log(T, E)
    m = (lt < c) & HU[lu]; lu, li, lt = lu[m], li[m], lt[m]
    o = np.lexsort((lt, lu)); lu, li, lt = lu[o], li[o], lt[o]
    nck = np.bincount(lu, minlength=NU)
    pos_from_end = np.empty(len(lu), np.int64)                    # 0 = most recent click
    st = np.r_[0, np.cumsum(nck)][lu]; pos_from_end = nck[lu] - 1 - (np.arange(len(lu)) - st)
    log(f"heavy-user clicks {len(lu)}")

    # ---- pre-cutoff slates of heavy users
    r_ev = T["r_ev"]; ro = np.argsort(r_ev, kind="stable")
    cand_all = T["r_item"][ro].reshape(-1, 10).astype(np.int64); Y_all = T["r_click"][ro].reshape(-1, 10).astype(bool)
    del ro
    sev = np.flatnonzero((ets < c) & HU[eu]); sev = sev[np.lexsort((ets[sev], eu[sev]))]
    C_s, Y_s, U_s, TS_s = cand_all[sev], Y_all[sev], eu[sev], ets[sev]
    del cand_all, Y_all, T, E, r_ev
    log(f"heavy-user pre-cutoff slates {len(sev)}")

    F = {}
    rows = np.flatnonzero(heavy); ur = u_row[rows]; ir = it_row[rows]

    def put(name, vals):
        a = np.full(len(R), np.nan, F32); a[rows] = vals; F[name] = a

    for gk, G in geo.items():
        Vc = G[li]                                                # click vectors
        Q = np.zeros((NU, G.shape[1])); np.add.at(Q, lu, Vc)
        Qm = Q / np.maximum(nck, 1)[:, None]
        Rl = np.linalg.norm(Qm, axis=1)                           # resultant length
        qa = unit(Qm)
        cos_all = (qa[ur] * G[ir]).sum(1)
        # dispersion (user-level)
        n = nck.astype(float); pair = (n * n * Rl ** 2 - n) / np.maximum(n * (n - 1), 1)
        put(f"disp_{gk}_R", Rl[ur]); put(f"disp_{gk}_pair", pair[ur])
        put(f"disp_{gk}_cosxR", cos_all * Rl[ur])
        if gk == "s":
            put("disp_nclk", np.log1p(nck[ur]))
        put(f"base_{gk}_cosall", cos_all)
        # last-k
        for k in (10, 3):
            mk = pos_from_end < k
            Qk = np.zeros((NU, G.shape[1])); np.add.at(Qk, lu[mk], Vc[mk])
            ck = (unit(Qk)[ur] * G[ir]).sum(1)
            put(f"last_{gk}_cos{k}", ck); put(f"last_{gk}_d{k}", ck - cos_all)
        # kernel / max / top3 over all clicks: row x click pairs, chunked by rows
        off = np.r_[0, np.cumsum(nck)]
        kd4 = np.empty(len(rows)); kd12 = np.empty(len(rows)); mx = np.empty(len(rows)); t3 = np.empty(len(rows))
        CH = 20000
        for a in range(0, len(rows), CH):
            rr = np.arange(a, min(a + CH, len(rows)))
            cnt = nck[ur[rr]]; seg = np.repeat(np.arange(len(rr)), cnt)
            idx = np.repeat(off[ur[rr]], cnt) + (np.arange(cnt.sum()) - np.repeat(np.cumsum(cnt) - cnt, cnt))
            z = (Vc[idx] * G[ir[rr]][seg]).sum(1)
            kd4[rr] = lse_rows(4 * (z - 1), seg, len(rr)) - np.log(cnt)
            kd12[rr] = lse_rows(12 * (z - 1), seg, len(rr)) - np.log(cnt)
            m_ = np.full(len(rr), -np.inf); np.maximum.at(m_, seg, z); mx[rr] = m_
            # top-3 mean: sort z within segment
            oo = np.lexsort((-z, seg)); zs = z[oo]; sg = seg[oo]
            rk = np.arange(len(zs)) - np.repeat(np.cumsum(cnt) - cnt, cnt)
            k3 = rk < 3; t3[rr] = np.bincount(sg[k3], zs[k3], minlength=len(rr)) / np.minimum(cnt, 3)
        put(f"kern_{gk}_k4", kd4); put(f"kern_{gk}_k12", kd12); put(f"kern_{gk}_max", mx); put(f"kern_{gk}_top3", t3)
        # spherical 2-means per user (heavy users only), init: c1 = qa, c2 = click least similar to qa
        users = np.flatnonzero(HU & (nck > 0))
        uix = np.full(NU, -1); uix[users] = np.arange(len(users))
        ul = uix[lu]
        z0 = (Vc * qa[lu]).sum(1)
        far = np.full(len(users), np.inf); arg = np.zeros(len(users), np.int64)
        oo = np.lexsort((z0, ul)); first = np.r_[True, ul[oo][1:] != ul[oo][:-1]]
        arg[ul[oo][first]] = oo[first]
        C1, C2 = qa[users].copy(), Vc[arg].copy()
        for _ in range(15):
            a1 = (Vc * C1[ul]).sum(1) >= (Vc * C2[ul]).sum(1)
            S1 = np.zeros_like(C1); S2 = np.zeros_like(C2)
            np.add.at(S1, ul[a1], Vc[a1]); np.add.at(S2, ul[~a1], Vc[~a1])
            n1 = np.bincount(ul[a1], minlength=len(users)); n2 = np.bincount(ul[~a1], minlength=len(users))
            C1 = np.where(n1[:, None] > 0, unit(S1), C1); C2 = np.where(n2[:, None] > 0, unit(S2), C2)
        w1 = n1 / np.maximum(n1 + n2, 1)
        ux = uix[ur]
        c1, c2 = (C1[ux] * G[ir]).sum(1), (C2[ux] * G[ir]).sum(1)
        wa, wb = w1[ux], 1 - w1[ux]
        put(f"mix_{gk}_max", np.maximum(c1, c2))
        put(f"mix_{gk}_lse", np.log(np.maximum(wa, 1e-6) * np.exp(5 * c1) + np.maximum(wb, 1e-6) * np.exp(5 * c2)) / 5)
        put(f"mix_{gk}_wmin", np.minimum(wa, wb)); put(f"mix_{gk}_sep", (C1[ux] * C2[ux]).sum(1))
        put(f"mix_{gk}_minor", np.where(wa < wb, c1, c2))
        del Vc
        log(f"geo {gk}: disp/last/kern/mix done")

        # skips
        sk = ~Y_s
        su = np.repeat(U_s, 10)[sk.ravel()]; si = C_s.ravel()[sk.ravel()]
        Qs = np.zeros((NU, G.shape[1])); np.add.at(Qs, su, G[si]); ns = np.bincount(su, minlength=NU)
        Qsm = Qs / np.maximum(ns, 1)[:, None]
        put(f"skip_{gk}_cosmean", (Qsm[ur] * G[ir]).sum(1))
        put(f"skip_{gk}_contrast", ((Qm - Qsm)[ur] * G[ir]).sum(1))
        # skips of the user's last 5 slates: max cos
        nsl = np.bincount(U_s, minlength=NU); offs = np.r_[0, np.cumsum(nsl)]
        rank_end = nsl[U_s] - 1 - (np.arange(len(U_s)) - offs[U_s])
        recent = rank_end < 5
        rsk = (sk & recent[:, None]).ravel()
        ru_, ri_ = np.repeat(U_s, 10)[rsk], C_s.ravel()[rsk]
        o2 = np.argsort(ru_, kind="stable"); ru_, ri_ = ru_[o2], ri_[o2]
        nr = np.bincount(ru_, minlength=NU); offr = np.r_[0, np.cumsum(nr)]
        mxs = np.full(len(rows), np.nan); kds = np.full(len(rows), np.nan)
        for a in range(0, len(rows), CH):
            rr = np.arange(a, min(a + CH, len(rows)))
            cnt = nr[ur[rr]]; seg = np.repeat(np.arange(len(rr)), cnt)
            idx = np.repeat(offr[ur[rr]], cnt) + (np.arange(cnt.sum()) - np.repeat(np.cumsum(cnt) - cnt, cnt))
            z = (G[ri_[idx]] * G[ir[rr]][seg]).sum(1)
            m_ = np.full(len(rr), -np.inf); np.maximum.at(m_, seg, z)
            kk = lse_rows(12 * (z - 1), seg, len(rr)) - np.log(np.maximum(cnt, 1))
            ok = cnt > 0; mxs[rr[ok]] = m_[ok]; kds[rr[ok]] = kk[ok]
        put(f"skip_{gk}_recmax", mxs); put(f"skip_{gk}_reck12", kds)
        log(f"geo {gk}: skip done; mem {[round(x, 2) for x in mem()]}")

        # ---- per-user beta_u, cross-fitted: taste from clicks in the other parity of slates + all non-slate clicks
        # the click log has slate clicks and history clicks mixed; use slates for the likelihood, and for the taste use
        # all log clicks minus the clicks of the same-parity slates (approximation: subtract slate-click vectors).
        par = (np.arange(len(U_s)) - offs[U_s]) % 2
        Yf = Y_s.astype(float)
        sc_vec = np.einsum("ej,ejd->ed", Yf, G[C_s])           # sum of clicked vectors per slate
        Qp = [np.zeros((NU, G.shape[1])) for _ in range(2)]; Np = [np.zeros(NU) for _ in range(2)]
        for p_ in (0, 1):
            mm = par == p_
            np.add.at(Qp[p_], U_s[mm], sc_vec[mm]); np.add.at(Np[p_], U_s[mm], Yf[mm].sum(1))
        cl = Y_s.any(1)
        ev = np.flatnonzero(cl)
        # taste for slate e: (Q_all - Q_{parity(e)}) normalised
        qx = unit(Q[U_s[ev]] - np.stack([Qp[0], Qp[1]])[par[ev], U_s[ev]])
        Sc = np.einsum("ed,ejd->ej", qx, G[C_s[ev]])               # (nev, 10) cos scores
        Ye = Yf[ev]; ue = U_s[ev]; nce = Ye.sum(1)

        def newton(beta, tau, b0, users_of_ev):
            for _ in range(12):
                Z = beta[users_of_ev][:, None] * Sc; Z -= Z.max(1, keepdims=True)
                P = np.exp(Z); P /= P.sum(1, keepdims=True)
                Es = (P * Sc).sum(1); Vs = (P * Sc * Sc).sum(1) - Es ** 2
                g = (Ye * Sc).sum(1) - nce * Es; h = nce * Vs
                gu = np.bincount(users_of_ev, g, minlength=NU) - tau * (beta - b0)
                hu = np.bincount(users_of_ev, h, minlength=NU) + tau
                beta = beta + gu / hu
            return beta, hu

        b_pool, _ = newton(np.full(NU, 3.0), 0.0, 0.0, np.zeros(len(ev), np.int64))
        b0 = float(b_pool[0])
        bu, hu = newton(np.full(NU, b0), 0.25, b0, ue)
        log(f"geo {gk}: pooled beta {b0:.3f}; per-user beta pct {np.percentile(bu[HU], [5, 25, 50, 75, 95]).round(2)}")
        put(f"beta_{gk}_u", bu[ur]); put(f"beta_{gk}_x", bu[ur] * cos_all); put(f"beta_{gk}_info", np.log1p(hu[ur]))

        # ---- per-user 8-d / 14-d MNL taste vector, MAP prior N(b0 * qa_roc, s^2 I) with Rocchio prior mean
        qroc = unit(Qm - 0.8 * (ns / (ns + 50))[:, None] * Qsm)
        mu = b0 * qroc
        W = mu.copy(); lam = 1.0 / float(os.environ.get("Q26_S2", 4.0))
        Ge = G[C_s[ev]]
        for _ in range(10):
            Z = np.einsum("ed,ejd->ej", W[ue], Ge); Z -= Z.max(1, keepdims=True)
            P = np.exp(Z); P /= P.sum(1, keepdims=True)
            Mv = np.einsum("ej,ejd->ed", P, Ge)
            g = np.einsum("ej,ejd->ed", Ye, Ge) - nce[:, None] * Mv
            # per-slate Hessian: sum_j p v v^T - m m^T, times nce
            Hv = np.einsum("ej,ejd,ejf->edf", P, Ge, Ge) - Mv[:, :, None] * Mv[:, None, :]
            Hv *= nce[:, None, None]
            gu = np.zeros_like(W); np.add.at(gu, ue, g); gu -= lam * (W - mu)
            Hu = np.zeros((NU, G.shape[1], G.shape[1])); np.add.at(Hu, ue, Hv)
            Hu += lam * np.eye(G.shape[1])[None]
            W = W + np.linalg.solve(Hu, gu[..., None])[..., 0]
            del Hv, Hu
        sm = (W[ur] * G[ir]).sum(1)
        put(f"mnl_{gk}_score", sm); put(f"mnl_{gk}_norm", np.linalg.norm(W, axis=1)[ur])
        put(f"mnl_{gk}_cos", (unit(W)[ur] * G[ir]).sum(1))
        del Ge, Sc, qx
        log(f"geo {gk}: mnl done; |W| pct {np.percentile(np.linalg.norm(W[HU], axis=1), [5, 50, 95]).round(2)}")

    for k in list(F):
        if k.startswith(("disp_", "beta_s_u", "beta_f_u", "beta_s_info", "beta_f_info", "mix_s_wmin", "mix_f_wmin",
                         "mix_s_sep", "mix_f_sep", "mnl_s_norm", "mnl_f_norm")):
            continue
        v = F[k].reshape(-1, 10)
        F[k + "_dmax"] = (v - np.nanmax(np.where(np.isnan(v), -np.inf, v), 1, keepdims=True)).ravel().astype(F32)
    F["heavy"] = heavy
    np.savez("data/r5l_q26_va.npz", **F)
    log(f"saved {len(F)} arrays; mem free/rss/peak GB {[round(x, 2) for x in mem()]}")


if __name__ == "__main__":
    main()
