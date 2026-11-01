"""loop-magpie L1: signed observed-only ALS (clicks +1, skips -A on OBSERVED cells, no implicit zeros) + own LightGBM head.
Copied/extended from docs/LOOP_magpie/diag/mg_d2_signed_als.py. Fast normal equations: G = Wsparse @ vec(f f^T).

  MODE=raw   : fit at the VAL_DAY=4 cutoff, report raw p.q / cos and the fold-in versions (own history) on the pool rows.
  MODE=head  : fit at day-3 cutoff (train rows = day-3 events) and day-4 cutoff (val rows = pool rows), build the column
               set, LightGBM, write data/mg_l1_va.npy + data/mg_l1_Rva.npy (pool row order = va_rowidx).
  env: K, A, LAM, WS, SW, BIAS(0/1), TAG
Leak: fit at cutoff c uses impressions/labels with e_ts < c and history entries with h_ts < c only; a row's own
post-cutoff history (h_ts < its e_ts, from its own event's history log) enters only that row's fold-in / history columns.
"""
import os, time
import numpy as np
import scipy.sparse as sp
from scipy.stats import rankdata
from sklearn.metrics import roc_auc_score

D = os.environ.get("DATA_DIR", "data"); C4 = 1737676800; C3 = C4 - 86400
MODE = os.environ.get("MODE", "raw")
K = int(os.environ.get("K", 16)); A = float(os.environ.get("A", 0.3)); LAM = float(os.environ.get("LAM", 3.0))
WS = float(os.environ.get("WS", 0.25)); SW = int(os.environ.get("SW", 20)); BIAS = int(os.environ.get("BIAS", 0)); HCUT = int(os.environ.get("HCUT", 1)); INIT = os.environ.get("INIT", "rand")
TAG = os.environ.get("TAG", f"K{K}_A{A}_L{LAM}_W{WS}_B{BIAS}_{INIT}")
t0 = time.time()
z = np.load(f"{D}/train.npz"); PZ = np.load(os.environ.get("POOL", "C:/Users/luka/magpie_pool/pool_r6_rg.npz"))
r_ev, r_user, r_item, r_click = z["r_ev"], z["r_user"], z["r_item"], z["r_click"]
e_user, e_ts, e_tb, e_dt, h_off, h_item, h_ts = z["e_user"], z["e_ts"], z["e_tb"], z["e_dt"], z["h_off"], z["h_item"], z["h_ts"]
NU, NI = 54456, 50000
y = PZ["y_va"].astype(np.int8); ri = PZ["va_rowidx"]
rk = lambda v: rankdata(v) / len(v)
W0 = {'tsfx24g': 1, 'mnlx_lsf_k24_seed0': 4, 'mnlx_tsf_k16_seed0': 5, 'mnlx_tsf_k20_seed0': 3, 'mnlx_warm_k12_seed0': 2,
      'tsfxw14g': 1, 'tsfx20g': 2, 'tsfx16g': 8, 'lsfx24g': 6, 'rglgb': 16}
blend = rk(sum(W0[n] * rk(PZ[f"va_{n}"]) for n in W0)); rg = PZ["va_rglgb"]
ev_of_h = np.repeat(np.arange(len(e_user)), np.diff(h_off)).astype(np.int32); hu = e_user[ev_of_h]
# rows of each event, in r order (each event has exactly 10 rows)
ord_ev = np.argsort(r_ev, kind="stable"); ev_rows = ord_ev.reshape(-1, 10)   # ev_rows[e] = the 10 train rows of event e


def log(*a):
    print(*a, f"[{time.time()-t0:.0f}s]", flush=True)


def within_spearman(a, b):
    Ar = rankdata(a.reshape(-1, 10), axis=1); Br = rankdata(b.reshape(-1, 10), axis=1)
    Ar -= Ar.mean(1, keepdims=True); Br -= Br.mean(1, keepdims=True)
    den = np.sqrt((Ar * Ar).sum(1) * (Br * Br).sum(1)); ok = den > 0
    return float(((Ar * Br).sum(1)[ok] / den[ok]).mean())


def within_auc(s, yy=None):
    yy = y if yy is None else yy
    S = s.reshape(-1, 10); Y = yy.reshape(-1, 10); has = Y.sum(1) == 1
    S, Y = S[has], Y[has]; pos = (S * Y).sum(1, keepdims=True)
    return float(((S < pos).sum(1) + 0.5 * ((S == pos).sum(1) - 1)).mean() / 9)


def report(name, s):
    log(f"{name:30s} AUC {roc_auc_score(y, s):.5f} within-AUC {within_auc(s):.4f} | within Spearman vs blend "
        f"{within_spearman(s, blend):.4f} vs rglgb {within_spearman(s, rg):.4f}")


def fit(cut, seed=0):
    """signed ALS at cutoff `cut`. Returns dict with P, Q, Gu (user normal matrices incl. ridge), bu (user rhs), sets."""
    pre_row = (e_ts < cut)[r_ev]
    cu, ci, cc = r_user[pre_row], r_item[pre_row], r_click[pre_row]
    hk = h_ts < cut
    pos = np.unique(np.concatenate([hu[hk].astype(np.int64) * NI + h_item[hk], cu[cc == 1].astype(np.int64) * NI + ci[cc == 1]]))
    skp = np.unique(cu[cc == 0].astype(np.int64) * NI + ci[cc == 0]); skp = skp[~np.isin(skp, pos)]
    U = np.concatenate([pos // NI, skp // NI]).astype(np.int32); I = np.concatenate([pos % NI, skp % NI]).astype(np.int32)
    T = np.concatenate([np.ones(len(pos)), -A * np.ones(len(skp))])
    Wt = np.concatenate([np.ones(len(pos)), WS * np.ones(len(skp))])
    Wu = sp.csr_matrix((Wt, (U, I)), shape=(NU, NI)); WTu = sp.csr_matrix((Wt * T, (U, I)), shape=(NU, NI))
    Wi = Wu.T.tocsr(); WTi = WTu.T.tocsr()
    rng = np.random.default_rng(seed)
    KK = K + BIAS

    def solve(Wm, WTm, F, n):
        Z = (F[:, :, None] * F[:, None, :]).reshape(len(F), -1)
        G = np.asarray(Wm @ Z).reshape(n, F.shape[1], F.shape[1]); b = np.asarray(WTm @ F)
        G[:, np.arange(F.shape[1]), np.arange(F.shape[1])] += LAM
        return np.linalg.solve(G, b[:, :, None])[:, :, 0], G, b

    # factors: P (NU, K[+1 bias]) , Q (NI, K[+1 bias]); with BIAS, user's last col = b_u multiplies item const 1, etc.
    Q = rng.normal(0, 0.1, (NI, K)); bi = np.zeros(NI); P = np.zeros((NU, K)); bu = np.zeros(NU)
    if INIT == "svd":  # warm start from the truncated SVD of the signed (w*t) matrix; avoids the zero fixed point at high LAM
        from scipy.sparse.linalg import svds
        _, sv, vt = svds(WTu.astype(np.float64), k=K, random_state=seed)
        Q = vt.T * np.sqrt(sv)[None, :] + rng.normal(0, 1e-3, (NI, K))
    for s in range(SW):
        if BIAS:   # user solve: [p, b_u] against [q, 1], target t - b_i
            Wb = WTu - Wu.multiply(bi[None, :]).tocsr()
            X, G, b = solve(Wu, Wb, np.hstack([Q, np.ones((NI, 1))]), NU); P, bu = X[:, :K], X[:, K]
            Wb = WTi - Wi.multiply(bu[None, :]).tocsr()
            X, _, _ = solve(Wi, Wb, np.hstack([P, np.ones((NU, 1))]), NI); Q, bi = X[:, :K], X[:, K]
        else:
            P, G, b = solve(Wu, WTu, Q, NU)
            Q, _, _ = solve(Wi, WTi, P, NI)
    # final user normal matrices against the final Q (for fold-in and posterior variance)
    if BIAS:
        Wb = WTu - Wu.multiply(bi[None, :]).tocsr()
        X, G, b = solve(Wu, Wb, np.hstack([Q, np.ones((NI, 1))]), NU); P, bu = X[:, :K], X[:, K]
    else:
        P, G, b = solve(Wu, WTu, Q, NU)
    cnt = dict(u_clk=np.bincount(pos // NI, minlength=NU), u_skip=np.bincount(skp // NI, minlength=NU),
               i_clk=np.bincount(pos % NI, minlength=NI), i_skip=np.bincount(skp % NI, minlength=NI),
               i_rclk=np.bincount(ci[cc == 1], minlength=NI), i_rimp=np.bincount(ci, minlength=NI),
               i_hist=np.bincount(h_item[hk], minlength=NI))
    log(f"fit cut {cut}: obs {len(U)} (pos {len(pos)}, skip {len(skp)}) K {K} A {A} LAM {LAM} WS {WS} BIAS {BIAS} SW {SW}")
    return dict(P=P.astype(np.float32), Q=Q.astype(np.float32), G=G.astype(np.float32), b=b.astype(np.float32),
                bu=bu, bi=bi, pos=pos, skp=skp, cnt=cnt, cut=cut)


def event_features(F, evs, raw_only=False):
    """columns for the 10 rows of each event in evs (order: ev_rows[evs].ravel()). fold-in uses the event's own history
    with cut <= h_ts < e_ts; history columns use all of the event's own history (h_ts < e_ts)."""
    P, Q, G, b, cut = F["P"], F["Q"], F["G"], F["b"], F["cut"]
    qn = Q / (np.linalg.norm(Q, axis=1, keepdims=True) + 1e-6)
    KK = G.shape[1]
    Qa = np.hstack([Q, np.ones((NI, 1), np.float32)]) if BIAS else Q
    Za = (Qa[:, :, None] * Qa[:, None, :]).reshape(NI, -1)
    out = []
    for s in range(0, len(evs), 20000):
        E = evs[s:s + 20000]; nE = len(E); u = e_user[E]
        rows = ev_rows[E].ravel(); it = r_item[rows]; er = np.repeat(np.arange(nE), 10)
        # own history entries of these events
        lo, hi = h_off[E], h_off[E + 1]; ln = hi - lo
        hidx = np.concatenate([np.arange(a, c) for a, c in zip(lo, hi)]) if ln.sum() else np.zeros(0, np.int64)
        he = np.repeat(np.arange(nE), ln); hit = h_item[hidx]; hts = h_ts[hidx]
        if HCUT:  # val pool / eval rows never carry post-cutoff history (each user's first post-cutoff event), so the
            keep = hts < cut  # train rows drop it too to match; fold-in then is a no-op
            he, hit, hts = he[keep], hit[keep], hts[keep]; ln = np.bincount(he, minlength=nE)
        # fold-in: post-cutoff own history clicks, not already a positive pre-cutoff pair (dedupe per event)
        m = hts >= cut
        key = np.unique(he[m].astype(np.int64) * NI + hit[m]); fe = (key // NI).astype(np.int64); fi = (key % NI).astype(np.int32)
        fcode = u[fe].astype(np.int64) * NI + fi
        newp = ~np.isin(fcode, F["pos"]); fe, fi, fcode = fe[newp], fi[newp], fcode[newp]
        wasskip = np.isin(fcode, F["skp"]).astype(np.float64)
        # each new positive adds w=1, t=1; if it was a skip, remove w=WS, t=-A
        wq = np.ones(len(fe)) - WS * wasskip; wt = np.ones(len(fe)) + WS * A * wasskip
        Se = sp.csr_matrix((wq, (fe, fi)), shape=(nE, NI)); Te = sp.csr_matrix((wt, (fe, fi)), shape=(nE, NI))
        Ge = G[u] + np.asarray(Se @ Za).reshape(nE, KK, KK).astype(np.float32)
        be = b[u] + np.asarray(Te @ Qa).astype(np.float32)
        if BIAS:
            be = be - np.asarray(Se @ (F["bi"][:, None] * Qa)).astype(np.float32)
        pe = np.linalg.solve(Ge, be[:, :, None])[:, :, 0]
        nf = np.bincount(fe, minlength=nE)
        pu, pf = P[u], pe[:, :K]
        q = Q[it]
        c = {}
        c["dot0"] = (pu[er] * q).sum(1); c["dotf"] = (pf[er] * q).sum(1)
        pfn = pf / (np.linalg.norm(pf, axis=1, keepdims=True) + 1e-6)
        c["cosf"] = (pfn[er] * qn[it]).sum(1)
        if BIAS:
            c["bi"] = F["bi"][it]; c["dotf_b"] = c["dotf"] + c["bi"]
        if raw_only:
            out.append(c); continue
        # posterior variance q' Ge^-1 q
        Gi = np.linalg.inv(Ge)
        qa = Qa[it]
        q3 = qa.reshape(nE, 10, -1); c["pvar"] = np.einsum("ejk,ekl,ejl->ej", q3, Gi, q3).ravel()
        c["pnorm"] = np.linalg.norm(pf, axis=1)[er]; c["qnorm"] = np.linalg.norm(Q[it], axis=1)
        c["dot_ucb"] = c["dotf"] + np.sqrt(np.maximum(c["pvar"], 0))
        c["nfold"] = nf[er].astype(np.float32)
        # history-mean of q (all own history < e_ts), last click, max/mean cos to history
        hs = np.zeros((nE, K), np.float32); np.add.at(hs, he, qn[hit])
        hm = hs / np.maximum(ln, 1)[:, None]
        c["hmean_dot"] = (hm[er] * qn[it]).sum(1)
        hmn = hm / (np.linalg.norm(hm, axis=1, keepdims=True) + 1e-6); c["hmean_cos"] = (hmn[er] * qn[it]).sum(1)
        c["hlen"] = ln[er].astype(np.float32)
        # last click = the history entry with the largest h_ts per event
        last = np.full(nE, -1, np.int64); lts = np.zeros(nE)
        if len(hit):
            o = np.lexsort((hts, he)); ends = np.cumsum(ln) - 1; okE = ln > 0
            last[okE] = hit[o][ends[okE]]; lts[okE] = hts[o][ends[okE]]
        lq = np.where((last >= 0)[:, None], qn[np.maximum(last, 0)], 0)
        c["last_cos"] = (lq[er] * qn[it]).sum(1)
        c["dt_last"] = np.where(ln > 0, (e_ts[E] - lts) / 3600.0, -1)[er]
        # max/mean cos to each history item: pairs (row, hist entry) via event
        mx = np.full(len(rows), -2.0, np.float32); sm = np.zeros(len(rows), np.float32); same = np.zeros(len(rows), np.float32)
        hstart = np.concatenate([[0], np.cumsum(ln)[:-1]])
        for j in range(10):
            rj = np.arange(nE) * 10 + j
            rr = np.repeat(rj, ln)          # row index for each history entry of the event
            cs = (qn[it[rr]] * qn[hit]).sum(1)
            np.maximum.at(mx, rr, cs); np.add.at(sm, rr, cs); np.add.at(same, rr, (it[rr] == hit).astype(np.float32))
        c["hmax_cos"] = np.where(ln[er] > 0, mx, 0); c["hmean_cos2"] = sm / np.maximum(ln[er], 1); c["h_same"] = same
        cn = F["cnt"]
        c["u_clk"] = cn["u_clk"][u][er]; c["u_skip"] = cn["u_skip"][u][er]
        c["i_clk"] = cn["i_clk"][it]; c["i_skip"] = cn["i_skip"][it]; c["i_hist"] = cn["i_hist"][it]
        c["i_rimp"] = cn["i_rimp"][it]; c["i_ctr"] = (cn["i_rclk"][it] + 0.5) / (cn["i_rimp"][it] + 8)
        c["e_tb"] = e_tb[E][er]; c["e_dt"] = e_dt[E][er]
        # slate-relative versions
        for nm in ["dotf", "cosf", "hmean_cos", "hmax_cos", "dot_ucb", "pvar", "last_cos", "i_ctr", "qnorm"]:
            M = c[nm].reshape(nE, 10).astype(np.float64)
            c[nm + "_dmax"] = (M - M.max(1, keepdims=True)).ravel()
            c[nm + "_dmean"] = (M - M.mean(1, keepdims=True)).ravel()
            c[nm + "_rk"] = (rankdata(M, axis=1) / 10).ravel()
            if nm in ("dotf", "cosf", "dot_ucb"):
                lse = np.log(np.exp(M - M.max(1, keepdims=True)).sum(1, keepdims=True)) + M.max(1, keepdims=True)
                c[nm + "_sm"] = (M - lse).ravel(); c[nm + "_lse"] = np.repeat(lse.ravel(), 10)
        out.append(c)
        log(f"  features {s + nE}/{len(evs)} events")
    names = list(out[0])
    X = np.column_stack([np.concatenate([o[n] for o in out]).astype(np.float32) for n in names])
    rows = ev_rows[evs].ravel()
    return X, names, rows


# pool events, in pool row order (va_rowidx is grouped by event, 10 rows each). Map each pool row to its column row.
pev = r_ev[ri[::10]]


def to_pool(Xrows, vals):
    pos = {r: i for i, r in enumerate(Xrows.tolist())}
    return vals[np.array([pos[r] for r in ri.tolist()])]


if MODE == "raw":
    F = fit(C4)
    X, names, rows = event_features(F, pev, raw_only=True)
    for j, n in enumerate(names):
        report(f"{TAG} {n}", to_pool(rows, X[:, j].astype(np.float64)))
    if os.environ.get("SAVE_PQ"):
        np.savez(f"{D}/mg_l1_PQ_{TAG}.npz", P=F["P"], Q=F["Q"], bi=F["bi"])
    if os.environ.get("SAVE_RAW"):
        np.save(f"{D}/mg_l1_raw_{TAG}_va.npy", to_pool(rows, X[:, names.index('dotf')].astype(np.float64)))

if MODE == "head":
    import lightgbm as lgb
    Xs, ys = [], []
    for d in [int(x) for x in os.environ.get("TRDAYS", "3").split(",")]:
        cd = C4 - (4 - d) * 86400
        Fd = fit(cd)
        tr_ev = np.where((e_ts >= cd) & (e_ts < cd + 86400))[0]
        Xd, names, rows_tr = event_features(Fd, tr_ev); del Fd
        Xs.append(Xd); ys.append(r_click[rows_tr].astype(np.int8))
    Xtr = np.vstack(Xs); ytr = np.concatenate(ys); del Xs
    log(f"train rows {len(ytr)} ctr {ytr.mean():.4f}, {len(names)} cols")
    F4 = fit(C4)
    Xva, _, rows_va = event_features(F4, pev); del F4
    yva = r_click[rows_va]
    for j in [names.index("dotf"), names.index("cosf")]:
        report(f"raw {names[j]}", to_pool(rows_va, Xva[:, j].astype(np.float64)))
    prm = dict(objective="binary", learning_rate=0.05, num_leaves=63, min_data_in_leaf=200, feature_fraction=0.8,
               bagging_fraction=0.8, bagging_freq=1, lambda_l2=1.0, verbose=-1, num_threads=int(os.environ.get("NT", 6)))
    NR = int(os.environ.get("NR", 300)); preds = []
    for sd in range(int(os.environ.get("NSEED", 1))):
        prm["seed"] = sd
        bst = lgb.train(prm, lgb.Dataset(Xtr, ytr, feature_name=names), NR)
        preds.append(bst.predict(Xva)); log(f"seed {sd} val AUC (own rows) {roc_auc_score(yva, preds[-1]):.5f}")
    pv = np.mean(preds, 0)
    imp = sorted(zip(bst.feature_importance("gain"), names), reverse=True)[:15]
    log("top gain: " + ", ".join(f"{n} {g:.0f}" for g, n in imp))
    sv = to_pool(rows_va, pv)
    report(f"L1 head {TAG}", sv)
    OUTN = os.environ.get("OUTN", "mg_l1"); np.save(f"{D}/{OUTN}_va.npy", sv); np.save(f"{D}/mg_l1_Rva.npy", ri)
    log(f"saved data/{OUTN}_va.npy")

if MODE == "final":
    # Eval scores at the 27 Jan cutoff. The eval events are appended to the train arrays (shared user/item vocab from
    # convert.py), so fit() and event_features() run unchanged: fit(C7) only reads rows with e_ts < C7 (eval events are
    # all >= C7, so never in the fit; their r_click is a dummy 0) and history entries with h_ts < C7 (eval users'
    # pre-cutoff clicks, including warm-up clicks of users with no train rows). Head training frames: days 1..6
    # (cutoff c, targets in [c, c + 1 day)), the same construction as MODE=head's days 1..3.
    import lightgbm as lgb
    C7 = C4 + 3 * 86400
    ev = np.load(f"{D}/eval.npz", allow_pickle=False)
    nEt, nRt, nHt = len(e_user), len(r_ev), len(h_item)
    assert ev["e_ts"].min() >= C7 and e_ts.max() < C7
    r_ev = np.concatenate([r_ev, ev["r_ev"].astype(np.int64) + nEt]); r_user = np.concatenate([r_user, ev["r_user"]])
    r_item = np.concatenate([r_item, ev["r_item"]]); r_click = np.concatenate([r_click, np.zeros(len(ev["r_ev"]), r_click.dtype)])
    e_user = np.concatenate([e_user, ev["e_user"]]); e_ts = np.concatenate([e_ts, ev["e_ts"]])
    e_tb = np.concatenate([e_tb, ev["e_tb"]]); e_dt = np.concatenate([e_dt, ev["e_dt"]])
    h_off = np.concatenate([h_off[:-1], ev["h_off"] + nHt]); h_item = np.concatenate([h_item, ev["h_item"]])
    h_ts = np.concatenate([h_ts, ev["h_ts"]])
    ev_of_h = np.repeat(np.arange(len(e_user)), np.diff(h_off)).astype(np.int32); hu = e_user[ev_of_h]
    ord_ev = np.argsort(r_ev, kind="stable"); ev_rows = ord_ev.reshape(-1, 10)
    assert (ev_rows[nEt:] >= nRt).all() and (e_user[r_ev] == r_user).all()
    Xs, ys = [], []
    for d in [int(x) for x in os.environ.get("TRDAYS", "1,2,3,4,5,6").split(",")]:
        cd = C4 + (d - 4) * 86400
        Fd = fit(cd)
        tr_ev = np.where((e_ts >= cd) & (e_ts < min(cd + 86400, C7)))[0]
        Xd, names, rows_tr = event_features(Fd, tr_ev); del Fd
        Xs.append(Xd); ys.append(r_click[rows_tr].astype(np.int8)); log(f"frame day {d}: {len(tr_ev)} events")
    Xtr = np.vstack(Xs); ytr = np.concatenate(ys); del Xs
    log(f"train rows {len(ytr)} ctr {ytr.mean():.4f}, {len(names)} cols")
    F7 = fit(C7)
    Xev, _, rows_ev = event_features(F7, np.arange(nEt, len(e_user))); del F7
    prm = dict(objective="binary", learning_rate=0.05, num_leaves=63, min_data_in_leaf=200, feature_fraction=0.8,
               bagging_fraction=0.8, bagging_freq=1, lambda_l2=1.0, verbose=-1, num_threads=int(os.environ.get("NT", 6)))
    NR = int(os.environ.get("NR", 600)); preds = []
    for sd in range(int(os.environ.get("NSEED", 1))):
        prm["seed"] = sd
        bst = lgb.train(prm, lgb.Dataset(Xtr, ytr, feature_name=names), NR)
        preds.append(rk(bst.predict(Xev))); log(f"seed {sd} done")
    pe = np.empty(len(rows_ev)); pe[rows_ev - nRt] = np.mean(preds, 0)    # eval.npz row order
    assert len(pe) == 529390 and np.isfinite(pe).all()
    OUTN = os.environ.get("OUTN", "mg_l1"); os.makedirs(f"{D}/l1", exist_ok=True)
    np.save(f"{D}/l1/{OUTN}_ev.npy", pe); np.save(f"{D}/l1/mg_l1_Rev.npy", np.arange(len(pe)))
    log(f"saved {D}/l1/{OUTN}_ev.npy (eval.npz row order) + mg_l1_Rev.npy; eval mean rank {pe.mean():.4f}")
