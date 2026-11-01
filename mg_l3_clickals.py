"""loop-magpie L3: click-only lineage. Confidence-weighted implicit ALS (Hu-Koren-Volinsky) on the CLICK LOG ONLY (optionally
BM25-weighted), plus an own LightGBM head whose columns use no skip labels and no impression/exposure counts.
Self-written (numpy/scipy); structure copied from mg_l1_sals.py (fit / event_features / MODE=head|final).

  Implicit ALS: preference p_ui = 1 on every observed click pair (u, i) before the cutoff, 0 elsewhere (all 54k x 50k
  cells), confidence c_ui = 1 + ALPHA * w_ui on the click pairs (1 on all other cells), w_ui = 1 or the BM25 weight
  (users = documents, items = terms, tf = 1, normalised to mean 1 over the click pairs). Exact closed-form updates
  with the standard trick:  p_u = (Q'Q + LAM I + sum_{i in clicks(u)} (c_ui - 1) q_i q_i')^-1  sum_{i in clicks(u)} c_ui q_i
  (Q'Q is shared; the per-user sum is a sparse (users x items) @ vec(q q') product, so no zero is ever materialised).

  MODE=head  : fits at the cutoffs of TRDAYS (train frames: events in [c, c + 1 day), targets r_click) and at the VAL_DAY=4
               cutoff (val rows = pool rows). Writes data/<OUTN>_va.npy (head), data/<OUTN>_rawdot_va.npy,
               data/<OUTN>_rawcos_va.npy and data/<OUTN>_Rva.npy (= the pool's va_rowidx; all in that order).
  MODE=final : eval scores at the 27 Jan cutoff (eval events appended to the train arrays, as mg_l1_sals.py); head frames
               TRDAYS (default days 1..6). Writes data/l1/<OUTN>_ev.npy (+ _rawdot_ev, _rawcos_ev) in eval.npz row order and
               data/l1/mg_l3_Rev.npy (= arange).
  SMOKE=1    : tiny end-to-end run (K 8, 2 sweeps, 1 train day, a few thousand events, 20 rounds); outputs get a _smoke
               suffix and cover only the subset (not gateable).
  env: POOL, DATA_DIR, K, ALPHA, LAM, BM25 (0/1), BMK1, BMB, SW, INIT (rand|svd), HCUT, TRDAYS, NR, NSEED, NT, OUTN, SEED
Leak: the fit at cutoff c reads only clicks: train rows with e_ts < c and r_click == 1, and history entries with h_ts < c
(pre-cutoff clicks). Skip rows (r_click == 0) are never read as features; impressions are never counted. A row's own
history enters only its own history/fold-in columns; head training rows at cutoff c' use the c' fit; slate-relative
columns use only the row's own slate (its 10 candidate items). Eval labels do not exist (dummy zeros, never read).
"""
import os, time
import numpy as np
import scipy.sparse as sp
from scipy.stats import rankdata
from sklearn.metrics import roc_auc_score

SMOKE = int(os.environ.get("SMOKE", 0))
D = os.environ.get("DATA_DIR", "data"); C4 = 1737676800; C7 = C4 + 3 * 86400
MODE = os.environ.get("MODE", "head")
K = int(os.environ.get("K", 8 if SMOKE else 32)); ALPHA = float(os.environ.get("ALPHA", 20.0))
LAM = float(os.environ.get("LAM", 1.0)); BM25 = int(os.environ.get("BM25", 1))
BMK1 = float(os.environ.get("BMK1", 1.2)); BMB = float(os.environ.get("BMB", 0.75))
SW = int(os.environ.get("SW", 2 if SMOKE else 15)); INIT = os.environ.get("INIT", "rand"); HCUT = int(os.environ.get("HCUT", 1))
SEED = int(os.environ.get("SEED", 0)); CH = 20000
TAG = os.environ.get("TAG", f"K{K}_a{ALPHA}_l{LAM}_bm{BM25}_{INIT}")
OUTN = os.environ.get("OUTN", "mg_l3") + ("_smoke" if SMOKE else "")
NS_POOL, NS_TR = 2000, 3000   # SMOKE: pool events scored, train events per frame
t0 = time.time()
z = np.load(f"{D}/train.npz"); PZ = np.load(os.environ.get("POOL", "C:/Users/luka/magpie_pool/pool_r6_rg.npz"))
r_ev, r_user, r_item, r_click = z["r_ev"], z["r_user"], z["r_item"], z["r_click"]
e_user, e_ts, e_tb, e_dt, h_off, h_item, h_ts = z["e_user"], z["e_ts"], z["e_tb"], z["e_dt"], z["h_off"], z["h_item"], z["h_ts"]
NU, NI = 54456, 50000
assert r_user.max() < NU and r_item.max() < NI and h_item.max() < NI
y = PZ["y_va"].astype(np.int8); ri = PZ["va_rowidx"]
rk = lambda v: rankdata(v) / len(v)
W0 = {'tsfx24g': 1, 'mnlx_lsf_k24_seed0': 4, 'mnlx_tsf_k16_seed0': 5, 'mnlx_tsf_k20_seed0': 3, 'mnlx_warm_k12_seed0': 2,
      'tsfxw14g': 1, 'tsfx20g': 2, 'tsfx16g': 8, 'lsfx24g': 6, 'rglgb': 16}
blend = rk(sum(W0[n] * rk(PZ[f"va_{n}"]) for n in W0)); rg = PZ["va_rglgb"]
assert len(ri) == len(y) == len(blend) and len(ri) % 10 == 0
assert (r_ev[ri].reshape(-1, 10) == r_ev[ri[::10]][:, None]).all(), "pool rows not grouped by event in blocks of 10"
if SMOKE:
    ri, y, blend, rg = ri[:NS_POOL * 10], y[:NS_POOL * 10], blend[:NS_POOL * 10], rg[:NS_POOL * 10]
ev_of_h = np.repeat(np.arange(len(e_user)), np.diff(h_off)).astype(np.int32); hu = e_user[ev_of_h]
ord_ev = np.argsort(r_ev, kind="stable"); ev_rows = ord_ev.reshape(-1, 10)   # ev_rows[e] = the 10 train rows of event e
assert (r_ev[ev_rows] == np.arange(len(e_user))[:, None]).all()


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
    assert len(s) == len(y)
    log(f"{name:30s} AUC {roc_auc_score(y, s):.5f} within-AUC {within_auc(s):.4f} | within Spearman vs blend "
        f"{within_spearman(s, blend):.4f} vs rglgb {within_spearman(s, rg):.4f}")


def bm25_w(U, I, idf, dl, avgdl):
    """BM25 weight of click pair (U, I), tf = 1: idf_i * (K1 + 1) / (1 + K1 * (1 - B + B * dl_u / avgdl))."""
    if not BM25:
        return np.ones(len(U))
    return idf[I] * (BMK1 + 1) / (1 + BMK1 * (1 - BMB + BMB * dl[U] / avgdl))


def half_step(Cm1, Cb, F, keepG=False):
    """closed-form iALS update of the rows of Cm1 (n x m, values c - 1 on click pairs) against fixed factors F (m x k):
    X_r = (F'F + LAM I + sum_j Cm1[r, j] f_j f_j')^-1 (sum_j Cb[r, j] f_j), with Cb = c on click pairs (target 1)."""
    n, k = Cm1.shape[0], F.shape[1]
    assert Cm1.shape[1] == F.shape[0] == Cb.shape[1] and Cb.shape[0] == n
    FtF = F.T @ F + LAM * np.eye(k)
    Z = (F[:, :, None] * F[:, None, :]).reshape(len(F), k * k)
    X = np.empty((n, k)); G = np.empty((n, k, k), np.float32) if keepG else None; B = np.empty((n, k)) if keepG else None
    for s in range(0, n, CH):
        e = min(s + CH, n)
        Gc = np.asarray(Cm1[s:e] @ Z).reshape(e - s, k, k) + FtF[None]
        bc = np.asarray(Cb[s:e] @ F)
        X[s:e] = np.linalg.solve(Gc, bc[:, :, None])[:, :, 0]
        if keepG:
            G[s:e] = Gc; B[s:e] = bc
    return X, G, B


def fit(cut, seed=SEED):
    """implicit ALS on the click log at cutoff `cut`. Returns factors, user normal matrices, click counts."""
    rclk = ((e_ts < cut)[r_ev]) & (r_click == 1)          # pre-cutoff train CLICKS only; skip rows never read
    hk = h_ts < cut                                        # pre-cutoff history clicks (any event's history log)
    Ua = np.concatenate([hu[hk], r_user[rclk]]).astype(np.int64)
    Ia = np.concatenate([h_item[hk], r_item[rclk]]).astype(np.int64)
    Ta = np.concatenate([h_ts[hk], e_ts[r_ev[rclk]]]).astype(np.int64)
    assert len(Ta) == 0 or Ta.max() < cut
    pos = np.unique(Ua * NI + Ia); U = (pos // NI).astype(np.int32); I = (pos % NI).astype(np.int32)
    dl = np.bincount(U, minlength=NU).astype(np.float64); df = np.bincount(I, minlength=NI).astype(np.float64)
    N = float((dl > 0).sum()); avgdl = dl[dl > 0].mean()
    idf = np.log((N - df + 0.5) / (df + 0.5) + 1.0)          # Lucene idf, always > 0
    w = bm25_w(U, I, idf, dl, avgdl); wmean = w.mean(); w = w / wmean
    assert np.isfinite(w).all() and (w > 0).all()
    Cm1 = sp.csr_matrix((ALPHA * w, (U, I)), shape=(NU, NI)); Cb = sp.csr_matrix((1 + ALPHA * w, (U, I)), shape=(NU, NI))
    Cm1i = Cm1.T.tocsr(); Cbi = Cb.T.tocsr()
    rng = np.random.default_rng(seed)
    Q = rng.normal(0, 0.1, (NI, K))
    if INIT == "svd":
        from scipy.sparse.linalg import svds
        _, sv, vt = svds(Cb.astype(np.float64), k=K, random_state=seed)
        Q = vt.T * np.sqrt(sv)[None, :] + rng.normal(0, 1e-3, (NI, K))
    for s in range(SW):
        P, _, _ = half_step(Cm1, Cb, Q)
        Q, _, _ = half_step(Cm1i, Cbi, P)
        if s == 0 or s == SW - 1 or s % 5 == 4:
            log(f"  sweep {s + 1}/{SW}: mean|p| {np.linalg.norm(P, axis=1).mean():.4f} mean|q| {np.linalg.norm(Q, axis=1).mean():.4f}")
    P, G, B = half_step(Cm1, Cb, Q, keepG=True)          # final users + their normal matrices against the final Q
    assert np.isfinite(P).all() and np.isfinite(Q).all()
    # click-only counts: distinct users per item (all / last 24 h / last 72 h), first/last click time per item
    cnt = dict(u_clk=dl.astype(np.float32), i_clk=df.astype(np.float32))
    for nm, wnd in (("i_clk24", 86400), ("i_clk72", 3 * 86400)):
        m = Ta >= cut - wnd
        cnt[nm] = np.bincount(np.unique(Ua[m] * NI + Ia[m]) % NI, minlength=NI).astype(np.float32)
    first = np.full(NI, cut, np.int64); last = np.full(NI, -1, np.int64)
    np.minimum.at(first, Ia, Ta); np.maximum.at(last, Ia, Ta)
    cnt["i_first_h"] = np.where(df > 0, (cut - first) / 3600.0, -1).astype(np.float32)
    cnt["i_last_h"] = np.where(df > 0, (cut - last) / 3600.0, -1).astype(np.float32)
    log(f"fit cut {cut}: click pairs {len(pos)} (users {int(N)}, items {(df > 0).sum()}) K {K} ALPHA {ALPHA} LAM {LAM} "
        f"BM25 {BM25} SW {SW} INIT {INIT}")
    return dict(P=P.astype(np.float32), Q=Q.astype(np.float32), G=G, b=B.astype(np.float32), pos=pos, cnt=cnt, cut=cut,
                idf=idf, dl=dl, avgdl=avgdl, wmean=wmean)


def event_features(F, evs):
    """columns for the 10 rows of each event in evs (order: ev_rows[evs].ravel()). No skip / impression quantities.
    fold-in uses the event's own history with cut <= h_ts < e_ts (a no-op with HCUT=1); history columns use the
    event's own history (h_ts < cut with HCUT=1, else h_ts < e_ts)."""
    P, Q, G, b, cut = F["P"], F["Q"], F["G"], F["b"], F["cut"]
    qn = Q / (np.linalg.norm(Q, axis=1, keepdims=True) + 1e-6)
    Za = (Q[:, :, None] * Q[:, None, :]).reshape(NI, -1) if not HCUT else None   # only the fold-in (HCUT=0) needs it
    out = []
    for s in range(0, len(evs), CH):
        E = evs[s:s + CH]; nE = len(E); u = e_user[E]
        rows = ev_rows[E].ravel(); it = r_item[rows]; er = np.repeat(np.arange(nE), 10)
        lo, hi = h_off[E], h_off[E + 1]; ln = hi - lo
        hidx = np.concatenate([np.arange(a, c) for a, c in zip(lo, hi)]) if ln.sum() else np.zeros(0, np.int64)
        he = np.repeat(np.arange(nE), ln); hit = h_item[hidx]; hts = h_ts[hidx]
        if HCUT:
            keep = hts < cut
            he, hit, hts = he[keep], hit[keep], hts[keep]; ln = np.bincount(he, minlength=nE)
        # fold-in: own post-cutoff history clicks not already a pre-cutoff click pair
        m = hts >= cut
        key = np.unique(he[m].astype(np.int64) * NI + hit[m]); fe = (key // NI).astype(np.int64); fi = (key % NI).astype(np.int32)
        newp = ~np.isin(u[fe].astype(np.int64) * NI + fi, F["pos"]); fe, fi = fe[newp], fi[newp]
        wf = ALPHA * bm25_w(u[fe], fi, F["idf"], F["dl"], F["avgdl"]) / F["wmean"]
        Ge = G[u].copy(); be = b[u].copy()
        if len(fe):
            Se = sp.csr_matrix((wf, (fe, fi)), shape=(nE, NI)); Te = sp.csr_matrix((1 + wf, (fe, fi)), shape=(nE, NI))
            Ge += np.asarray(Se @ Za).reshape(nE, K, K).astype(np.float32)
            be += np.asarray(Te @ Q).astype(np.float32)
        pf = np.linalg.solve(Ge, be[:, :, None])[:, :, 0]
        nf = np.bincount(fe, minlength=nE)
        pu = P[u]; q = Q[it]
        c = {}
        c["dot0"] = (pu[er] * q).sum(1); c["dotf"] = (pf[er] * q).sum(1)
        pfn = pf / (np.linalg.norm(pf, axis=1, keepdims=True) + 1e-6)
        c["cosf"] = (pfn[er] * qn[it]).sum(1)
        Gi = np.linalg.inv(Ge)
        q3 = q.reshape(nE, 10, K); c["pvar"] = np.einsum("ejk,ekl,ejl->ej", q3, Gi, q3).ravel()
        c["pnorm"] = np.linalg.norm(pf, axis=1)[er]; c["qnorm"] = np.linalg.norm(q, axis=1)
        c["dot_ucb"] = c["dotf"] + np.sqrt(np.maximum(c["pvar"], 0))
        c["nfold"] = nf[er].astype(np.float32)
        # own-history columns: history-mean of normalised q, last click, max/mean cos to each history item
        hs = np.zeros((nE, K), np.float32); np.add.at(hs, he, qn[hit])
        hm = hs / np.maximum(ln, 1)[:, None]
        c["hmean_dot"] = (hm[er] * qn[it]).sum(1)
        hmn = hm / (np.linalg.norm(hm, axis=1, keepdims=True) + 1e-6); c["hmean_cos"] = (hmn[er] * qn[it]).sum(1)
        c["hlen"] = ln[er].astype(np.float32)
        last = np.full(nE, -1, np.int64); lts = np.zeros(nE)
        if len(hit):
            o = np.lexsort((hts, he)); ends = np.cumsum(ln) - 1; okE = ln > 0
            last[okE] = hit[o][ends[okE]]; lts[okE] = hts[o][ends[okE]]
        lq = np.where((last >= 0)[:, None], qn[np.maximum(last, 0)], 0)
        c["last_cos"] = (lq[er] * qn[it]).sum(1)
        c["dt_last"] = np.where(ln > 0, (e_ts[E] - lts) / 3600.0, -1)[er]
        mx = np.full(len(rows), -2.0, np.float32); sm = np.zeros(len(rows), np.float32); same = np.zeros(len(rows), np.float32)
        for j in range(10):
            rj = np.arange(nE) * 10 + j
            rr = np.repeat(rj, ln)          # row index for each history entry of the event (he is sorted, ln matches)
            cs = (qn[it[rr]] * qn[hit]).sum(1)
            np.maximum.at(mx, rr, cs); np.add.at(sm, rr, cs); np.add.at(same, rr, (it[rr] == hit).astype(np.float32))
        c["hmax_cos"] = np.where(ln[er] > 0, mx, 0); c["hmean_cos2"] = sm / np.maximum(ln[er], 1); c["h_same"] = same
        cn = F["cnt"]
        c["u_clk"] = cn["u_clk"][u][er]
        for nm in ("i_clk", "i_clk24", "i_clk72", "i_first_h", "i_last_h"):
            c[nm] = cn[nm][it]
        c["e_tb"] = e_tb[E][er]; c["e_dt"] = e_dt[E][er]
        # slate-relative versions (the row's own slate only)
        for nm in ["dotf", "cosf", "hmean_cos", "hmax_cos", "dot_ucb", "pvar", "last_cos", "i_clk", "i_clk24", "qnorm"]:
            M = c[nm].reshape(nE, 10).astype(np.float64)
            c[nm + "_dmax"] = (M - M.max(1, keepdims=True)).ravel()
            c[nm + "_dmean"] = (M - M.mean(1, keepdims=True)).ravel()
            c[nm + "_rk"] = (rankdata(M, axis=1) / 10).ravel()
            if nm in ("dotf", "cosf", "dot_ucb"):
                lse = np.log(np.exp(M - M.max(1, keepdims=True)).sum(1, keepdims=True)) + M.max(1, keepdims=True)
                c[nm + "_sm"] = (M - lse).ravel(); c[nm + "_lse"] = np.repeat(lse.ravel(), 10)
        for nm in c:
            assert len(c[nm]) == 10 * nE, nm
        out.append(c)
        log(f"  features {s + nE}/{len(evs)} events")
    names = list(out[0])
    X = np.column_stack([np.concatenate([o[n] for o in out]).astype(np.float32) for n in names])
    rows = ev_rows[evs].ravel()
    assert X.shape == (len(rows), len(names)) and np.isfinite(X).all()
    return X, names, rows


def pick(evs, n, seed=0):
    """SMOKE: a sorted random subset of n events."""
    if not SMOKE or len(evs) <= n:
        return evs
    return np.sort(np.random.default_rng(seed).choice(evs, n, replace=False))


def lgb_params():
    return dict(objective="binary", learning_rate=0.05, num_leaves=63, min_data_in_leaf=20 if SMOKE else 200,
                feature_fraction=0.8, bagging_fraction=0.8, bagging_freq=1, lambda_l2=1.0, verbose=-1,
                num_threads=int(os.environ.get("NT", 6)))


# pool events, in pool row order (va_rowidx is grouped by event, 10 rows each). Map each pool row to its column row.
pev = r_ev[ri[::10]]


def to_pool(Xrows, vals):
    pos = {r: i for i, r in enumerate(Xrows.tolist())}
    out = vals[np.array([pos[r] for r in ri.tolist()])]
    assert len(out) == len(ri)
    return out


log(f"L3 MODE {MODE} SMOKE {SMOKE} TAG {TAG} OUTN {OUTN}")

if MODE == "head":
    import lightgbm as lgb
    Xs, ys = [], []
    for d in [int(x) for x in os.environ.get("TRDAYS", "3" if SMOKE else "1,2,3").split(",")]:
        assert 1 <= d <= 3, "head mode trains on frames strictly before the VAL_DAY=4 cutoff"
        cd = C4 - (4 - d) * 86400
        Fd = fit(cd)
        tr_ev = pick(np.where((e_ts >= cd) & (e_ts < cd + 86400))[0], NS_TR, d)
        Xd, names, rows_tr = event_features(Fd, tr_ev); del Fd
        Xs.append(Xd); ys.append(r_click[rows_tr].astype(np.int8)); log(f"frame day {d}: {len(tr_ev)} events")
    Xtr = np.vstack(Xs); ytr = np.concatenate(ys); del Xs
    log(f"train rows {len(ytr)} ctr {ytr.mean():.4f}, {len(names)} cols")
    F4 = fit(C4)
    Xva, _, rows_va = event_features(F4, pev); del F4
    yva = r_click[rows_va]
    assert (to_pool(rows_va, yva) == y).all(), "pool labels misaligned"
    raw = {}
    for nm in ("dot0", "dotf", "cosf"):
        raw[nm] = to_pool(rows_va, Xva[:, names.index(nm)].astype(np.float64)); report(f"raw {TAG} {nm}", raw[nm])
    prm = lgb_params()
    NR = int(os.environ.get("NR", 20 if SMOKE else 400)); preds = []
    for sd in range(int(os.environ.get("NSEED", 1))):
        prm["seed"] = sd
        bst = lgb.train(prm, lgb.Dataset(Xtr, ytr, feature_name=names), NR)
        preds.append(bst.predict(Xva)); log(f"seed {sd} val AUC (own rows) {roc_auc_score(yva, preds[-1]):.5f}")
    pv = np.mean(preds, 0)
    imp = sorted(zip(bst.feature_importance("gain"), names), reverse=True)[:15]
    log("top gain: " + ", ".join(f"{n} {g:.0f}" for g, n in imp))
    sv = to_pool(rows_va, pv)
    assert sv.shape == (len(ri),) and np.isfinite(sv).all()
    report(f"L3 head {TAG}", sv)
    np.save(f"{D}/{OUTN}_va.npy", sv); np.save(f"{D}/{OUTN}_Rva.npy", ri)
    np.save(f"{D}/{OUTN}_rawdot_va.npy", raw["dotf"]); np.save(f"{D}/{OUTN}_rawcos_va.npy", raw["cosf"])
    log(f"saved {D}/{OUTN}_va.npy, {OUTN}_rawdot_va.npy, {OUTN}_rawcos_va.npy, rows {D}/{OUTN}_Rva.npy ({len(ri)} rows)")

if MODE == "final":
    # Eval scores at the 27 Jan cutoff, as mg_l1_sals.py MODE=final: eval events appended to the train arrays (shared
    # vocab); fit(C7) reads only clicks with e_ts < C7 / h_ts < C7, so the appended eval rows (all >= C7, dummy r_click 0)
    # never enter a fit; event_features then scores them.
    import lightgbm as lgb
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
    assert (ev_rows[nEt:] >= nRt).all() and (e_user[r_ev] == r_user).all() and len(h_off) == len(e_user) + 1
    assert r_user.max() < NU and r_item.max() < NI and h_item.max() < NI
    Xs, ys = [], []
    for d in [int(x) for x in os.environ.get("TRDAYS", "6" if SMOKE else "1,2,3,4,5,6").split(",")]:
        assert 1 <= d <= 6
        cd = C4 + (d - 4) * 86400
        Fd = fit(cd)
        tr_ev = pick(np.where((e_ts >= cd) & (e_ts < min(cd + 86400, C7)))[0], NS_TR, d)
        assert (tr_ev < nEt).all()
        Xd, names, rows_tr = event_features(Fd, tr_ev); del Fd
        Xs.append(Xd); ys.append(r_click[rows_tr].astype(np.int8)); log(f"frame day {d}: {len(tr_ev)} events")
    Xtr = np.vstack(Xs); ytr = np.concatenate(ys); del Xs
    log(f"train rows {len(ytr)} ctr {ytr.mean():.4f}, {len(names)} cols")
    F7 = fit(C7)
    evs = np.arange(nEt, len(e_user))
    if SMOKE:
        evs = evs[:NS_POOL]
    Xev, _, rows_ev = event_features(F7, evs); del F7
    prm = lgb_params()
    NR = int(os.environ.get("NR", 20 if SMOKE else 660)); preds = []
    for sd in range(int(os.environ.get("NSEED", 1))):
        prm["seed"] = sd
        bst = lgb.train(prm, lgb.Dataset(Xtr, ytr, feature_name=names), NR)
        preds.append(rk(bst.predict(Xev))); log(f"seed {sd} done")
    nRev = len(ev["r_ev"])
    os.makedirs(f"{D}/l1", exist_ok=True)
    for suf, val in (("", np.mean(preds, 0)), ("_rawdot", Xev[:, names.index("dotf")]), ("_rawcos", Xev[:, names.index("cosf")])):
        pe = np.full(nRev, np.nan); pe[rows_ev - nRt] = val             # eval.npz row order
        if not SMOKE:
            assert len(pe) == 529390 and np.isfinite(pe).all()
        else:
            assert np.isfinite(pe[rows_ev - nRt]).all()
        np.save(f"{D}/l1/{OUTN}{suf}_ev.npy", pe)
    if not SMOKE:
        np.save(f"{D}/l1/mg_l3_Rev.npy", np.arange(nRev))
    log(f"saved {D}/l1/{OUTN}_ev.npy (+ _rawdot_ev, _rawcos_ev; eval.npz row order) + mg_l3_Rev.npy")
