"""loop-magpie L8: pairwise-difference factorisation + own LightGBM head (queue item L8, docs/LOOP_magpie/QUEUE.md).
Self-written numpy/scipy; structure copied from mg_l1_sals.py / mg_l3_clickals.py (fit / event_features / MODE=head|final).

  Model at cutoff c (all data strictly before c):
    pair rows   : for every pre-cutoff slate with >= 1 click and >= 1 skip, every (clicked j, skipped i) pair of that slate:
                  p_u.(q_j - q_i) + (b_j - b_i) = 1, weight 1 (PNORM=1: 1 / #clicks of the slate)
    absolute    : every distinct pre-cutoff history-log click (u, i): p_u.q_i + b_i = 1 at weight WH (weak; no slate)
    no-click    : NOCLK=1 only: every item of a pre-cutoff no-click slate: p_u.q_i + b_i = TN at weight WN
    ridge LAM on p, q, b. b = item bias (IBIAS=1; IBIAS=0 keeps b = 0). Squared loss everywhere.
  User step: exact closed form, G_u = sum w d d' + sum w q q' + LAM I with d = q_j - q_i (pair list chunked; same
  sparse @ vec(f f') trick as L1). Item step: Jacobi: every item's [q, b] solved in closed form against [p_u, 1] with the
  pair targets residualised on the partner's CURRENT vector (winner rows: 1 + p.q_loser + b_loser; loser rows:
  p.q_winner + b_winner - 1), all items at once, then damped: Q <- DAMP * Q_old + (1 - DAMP) * Q_solve. If the
  objective rises > 1% in a sweep the damping is raised by 0.2 (cap 0.9) and logged.
  Init: INIT=l1 (default): L1's signed observed-only ALS (SVD init, A, WS, L1LAM, L1SW sweeps) -> its Q; INIT=svd: the
  SVD of L1's signed matrix; INIT=rand.

  MODE=head  : fits at the cutoffs of TRDAYS (train frames: events in [c, c + 1 day), targets r_click) and at the VAL_DAY=4
               cutoff (val rows = pool rows; raw dot+bias reported on the pool every 5 sweeps). Writes data/<OUTN>_va.npy
               (head), data/<OUTN>_raw_va.npy (raw p.q + b) and data/<OUTN>_Rva.npy (= the pool's va_rowidx), all in
               that order.
  MODE=final : eval scores at the 27 Jan cutoff (eval events appended to the train arrays, as mg_l1_sals.py); head frames
               TRDAYS (default 1..6). Writes data/l1/<OUTN>_ev.npy and data/l1/<OUTN>_raw_ev.npy in eval.npz row order
               and data/l1/mg_l8_Rev.npy (= arange).
  SMOKE=1    : tiny end-to-end run (K 8, 2 sweeps, 2 L1-init sweeps, 1 train day, a few thousand events, 20 rounds);
               outputs get a _smoke suffix and cover only the subset (not gateable).
  env: POOL, DATA_DIR, K, LAM, WH, NOCLK, WN, TN, DAMP, IBIAS, PNORM, SW, INIT (l1|svd|rand), A, WS, L1LAM, L1SW, HCUT,
       SEED, TRDAYS, NR, NSEED, NT, OUTN, TAG
Leak: the fit at cutoff c reads only slates (impressions + labels) with e_ts < c (asserted; eval events never) and
history entries with h_ts < c. Scored slates (frame events in [c, c + 1 day), pool events >= VAL cutoff, eval events)
have e_ts >= c (asserted), so they contribute no pair and no row; their 10 items enter only as candidate columns.
A row's own history enters only its own history/fold-in columns (HCUT=1: h_ts < c, fold-in a no-op). Head training
rows at cutoff c' use the c' fit. Slate-relative columns use only the row's own slate. Eval labels (dummy 0) never read.
"""
import os, time
import numpy as np
import scipy.sparse as sp
from scipy.stats import rankdata
from sklearn.metrics import roc_auc_score

SMOKE = int(os.environ.get("SMOKE", 0))
D = os.environ.get("DATA_DIR", "data"); C4 = 1737676800; C7 = C4 + 3 * 86400
MODE = os.environ.get("MODE", "head")
K = int(os.environ.get("K", 8 if SMOKE else 16)); LAM = float(os.environ.get("LAM", 3.0))
WH = float(os.environ.get("WH", 0.5)); NOCLK = int(os.environ.get("NOCLK", 0)); WN = float(os.environ.get("WN", 0.05))
TN = float(os.environ.get("TN", -0.1)); DAMP = float(os.environ.get("DAMP", 0.5)); IBIAS = int(os.environ.get("IBIAS", 1))
PNORM = int(os.environ.get("PNORM", 0))
SW = int(os.environ.get("SW", 2 if SMOKE else 25)); INIT = os.environ.get("INIT", "l1")
A = float(os.environ.get("A", 0.3)); WS = float(os.environ.get("WS", 0.1)); L1LAM = float(os.environ.get("L1LAM", 3.0))
L1SW = int(os.environ.get("L1SW", 2 if SMOKE else 10))
HCUT = int(os.environ.get("HCUT", 1)); SEED = int(os.environ.get("SEED", 0)); CH = 20000
assert INIT in ("l1", "svd", "rand") and 0.0 <= DAMP < 1.0 and IBIAS in (0, 1) and MODE in ("head", "final", "lib")   # lib: mg_head.py adapter import
TAG = os.environ.get("TAG", f"K{K}_l{LAM}_wh{WH}_n{NOCLK}_d{DAMP}_b{IBIAS}_p{PNORM}_{INIT}")
OUTN = os.environ.get("OUTN", "mg_l8") + ("_smoke" if SMOKE else "")
PCH = max(10000, int(4e7 // ((K + 1) ** 2)))   # pair chunk: <= ~320 MB of float64 outer products
NS_POOL, NS_TR = 2000, 3000   # SMOKE: pool events scored, train events per frame
t0 = time.time()
z = np.load(f"{D}/train.npz"); PZ = np.load(os.environ.get("POOL", "C:/Users/luka/magpie_pool/pool_r6_rg.npz"))
r_ev, r_user, r_item, r_click = z["r_ev"], z["r_user"], z["r_item"], z["r_click"]
e_user, e_ts, e_tb, e_dt, h_off, h_item, h_ts = z["e_user"], z["e_ts"], z["e_tb"], z["e_dt"], z["h_off"], z["h_item"], z["h_ts"]
NU, NI = 54456, 50000
NTR_EV = len(e_user)          # train events; appended eval events (MODE=final) have indices >= NTR_EV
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


def rowdot(Pm, ui, Qm, ii):
    """(Pm[ui] * Qm[ii]).sum(1), chunked."""
    assert len(ui) == len(ii)
    out = np.empty(len(ui))
    for s in range(0, len(ui), PCH):
        out[s:s + PCH] = (Pm[ui[s:s + PCH]] * Qm[ii[s:s + PCH]]).sum(1)
    return out


def ridge(Wm, WTm, F, lam):
    """L1's closed-form ridge solve of every row of Wm against fixed factors F (weights Wm, weighted targets WTm)."""
    k = F.shape[1]; n = Wm.shape[0]
    Z = (F[:, :, None] * F[:, None, :]).reshape(len(F), k * k)
    G = np.asarray(Wm @ Z).reshape(n, k, k); b = np.asarray(WTm @ F)
    G[:, np.arange(k), np.arange(k)] += lam
    return np.linalg.solve(G, b[:, :, None])[:, :, 0]


def init_Q(cut, rng):
    """INIT=rand: N(0, 0.1). svd / l1: L1's signed observed-only matrix (clicks + history +1 at weight 1, distinct skips
    -A at weight WS, pre-cutoff only), SVD start; l1 then runs L1SW sweeps of L1's ridge ALS and returns its Q."""
    if INIT == "rand":
        return rng.normal(0, 0.1, (NI, K))
    from scipy.sparse.linalg import svds
    pre_row = (e_ts < cut)[r_ev]
    cu, ci, cc = r_user[pre_row], r_item[pre_row], r_click[pre_row]
    hk = h_ts < cut
    pos = np.unique(np.concatenate([hu[hk].astype(np.int64) * NI + h_item[hk], cu[cc == 1].astype(np.int64) * NI + ci[cc == 1]]))
    skp = np.unique(cu[cc == 0].astype(np.int64) * NI + ci[cc == 0]); skp = skp[~np.isin(skp, pos)]
    U = np.concatenate([pos // NI, skp // NI]); I = np.concatenate([pos % NI, skp % NI])
    T = np.concatenate([np.ones(len(pos)), -A * np.ones(len(skp))]); Wt = np.concatenate([np.ones(len(pos)), WS * np.ones(len(skp))])
    Wu1 = sp.csr_matrix((Wt, (U, I)), shape=(NU, NI)); WTu1 = sp.csr_matrix((Wt * T, (U, I)), shape=(NU, NI))
    _, sv, vt = svds(WTu1.astype(np.float64), k=K, random_state=SEED)
    Q = vt.T * np.sqrt(sv)[None, :] + rng.normal(0, 1e-3, (NI, K))
    if INIT == "l1":
        Wi1, WTi1 = Wu1.T.tocsr(), WTu1.T.tocsr()
        for s in range(L1SW):
            P = ridge(Wu1, WTu1, Q, L1LAM); Q = ridge(Wi1, WTi1, P, L1LAM)
        log(f"  L1 init: {L1SW} signed-ALS sweeps (A {A} WS {WS} LAM {L1LAM}), mean|q| {np.linalg.norm(Q, axis=1).mean():.4f}")
    assert Q.shape == (NI, K) and np.isfinite(Q).all()
    return Q


def build_obs(cut):
    """pair list (winner item, loser item, user, weight) from pre-cutoff slates, absolute rows, counts."""
    pre_ev = np.where(e_ts < cut)[0]
    assert (pre_ev < NTR_EV).all(), "an eval event would enter the fit"
    R = ev_rows[pre_ev]; Cc = r_click[R].astype(np.int8); nclk = Cc.sum(1)
    assert R.shape == (len(pre_ev), 10) and (e_ts[r_ev[R[:, 0]]] < cut).all()
    mix = (nclk > 0) & (nclk < 10)
    Rm, Cm, nm = R[mix], Cc[mix], nclk[mix]
    wl, ll, ul, pl = [], [], [], []
    for a in range(10):
        for b in range(10):
            if a == b:
                continue
            m = (Cm[:, a] == 1) & (Cm[:, b] == 0)
            wl.append(r_item[Rm[m, a]]); ll.append(r_item[Rm[m, b]]); ul.append(r_user[Rm[m, a]])
            pl.append(1.0 / nm[m] if PNORM else np.ones(int(m.sum())))
    win = np.concatenate(wl).astype(np.int64); los = np.concatenate(ll).astype(np.int64)
    pu = np.concatenate(ul).astype(np.int64); pw = np.concatenate(pl).astype(np.float64)
    ok = win != los
    win, los, pu, pw = win[ok], los[ok], pu[ok], pw[ok]
    assert len(win) > 0 and len(win) == len(los) == len(pu) == len(pw)
    # absolute rows: distinct pre-cutoff history clicks (+1 at WH); optionally no-click slate items (TN at WN)
    hk = h_ts < cut
    hpos = np.unique(hu[hk].astype(np.int64) * NI + h_item[hk])
    Ua, Ia = [hpos // NI], [hpos % NI]; Wa, Ta = [WH * np.ones(len(hpos))], [np.ones(len(hpos))]
    R0 = R[nclk == 0]
    if NOCLK:
        Ua.append(r_user[R0].ravel().astype(np.int64)); Ia.append(r_item[R0].ravel().astype(np.int64))
        Wa.append(WN * np.ones(R0.size)); Ta.append(TN * np.ones(R0.size))
    Ua = np.concatenate(Ua).astype(np.int64); Ia = np.concatenate(Ia).astype(np.int64)
    Wa = np.concatenate(Wa); Ta = np.concatenate(Ta)
    pr = R.ravel(); cu, ci, cc = r_user[pr], r_item[pr], r_click[pr]
    bc = lambda v, n, w=None: np.bincount(v, weights=w, minlength=n).astype(np.float32)
    cnt = dict(u_clk=bc(cu[cc == 1], NU), u_skip=bc(cu[cc == 0], NU), u_hist=bc(hpos // NI, NU), u_npair=bc(pu, NU),
               i_win=bc(win, NI), i_los=bc(los, NI), i_hist=bc(hpos % NI, NI), i_rimp=bc(ci, NI), i_rclk=bc(ci[cc == 1], NI))
    log(f"obs cut {cut}: slates {len(pre_ev)} (mixed {mix.sum()}, no-click {len(R0)}), pairs {len(win)}, "
        f"hist abs {len(hpos)}, abs rows {len(Ua)}")
    return dict(win=win, los=los, pu=pu, pw=pw, Ua=Ua, Ia=Ia, Wa=Wa, Ta=Ta, hpos=hpos, cnt=cnt)


def fit(cut, probe=False):
    """pairwise-difference factorisation at cutoff `cut`. Returns P, Q, bi, final user normal matrices G and rhs b."""
    O = build_obs(cut)
    win, los, pu, pw, Ua, Ia, Wa, Ta = (O[k] for k in ("win", "los", "pu", "pw", "Ua", "Ia", "Wa", "Ta"))
    npair = len(win)
    Wu = sp.csr_matrix((Wa, (Ua, Ia)), shape=(NU, NI)); WTu = sp.csr_matrix((Wa * Ta, (Ua, Ia)), shape=(NU, NI))
    WTi = WTu.T.tocsr()
    # item-side weight matrix (fixed across sweeps): pair rows of every item as winner and as loser + absolute rows
    Gi_mat = (sp.csr_matrix((pw, (win, pu)), shape=(NI, NU)) + sp.csr_matrix((pw, (los, pu)), shape=(NI, NU))
              + Wu.T.tocsr()).tocsr()
    KK = K + IBIAS; arK = np.arange(K); arKK = np.arange(KK)
    rng = np.random.default_rng(SEED)
    Q = init_Q(cut, rng); bi = np.zeros(NI)

    def user_step(Q, bi):
        Zq = (Q[:, :, None] * Q[:, None, :]).reshape(NI, K * K)
        G = np.asarray(Wu @ Zq).reshape(NU, K, K).copy()
        rhs = np.asarray(WTu @ Q) - np.asarray(Wu @ (bi[:, None] * Q))     # absolute rows: target t - b_i
        for s in range(0, npair, PCH):
            w_, l_, u_, p_ = win[s:s + PCH], los[s:s + PCH], pu[s:s + PCH], pw[s:s + PCH]; n = len(w_)
            Dd = Q[w_] - Q[l_]; t = 1.0 - (bi[w_] - bi[l_])                 # pair rows: target 1 - (b_j - b_i)
            S = sp.csr_matrix((p_, (u_, np.arange(n))), shape=(NU, n))
            G += np.asarray(S @ (Dd[:, :, None] * Dd[:, None, :]).reshape(n, K * K)).reshape(NU, K, K)
            rhs += np.asarray(S @ (Dd * t[:, None]))
        G[:, arK, arK] += LAM
        P = np.linalg.solve(G, rhs[:, :, None])[:, :, 0]
        assert P.shape == (NU, K) and np.isfinite(P).all()
        return P, G, rhs

    def item_step(P, Q, bi, damp):
        Pa = np.hstack([P, np.ones((NU, 1))]) if IBIAS else P
        Qa = np.hstack([Q, bi[:, None]]) if IBIAS else Q
        Zp = (Pa[:, :, None] * Pa[:, None, :]).reshape(NU, KK * KK)
        G = np.asarray(Gi_mat @ Zp).reshape(NI, KK, KK).copy()
        G[:, arKK, arKK] += LAM
        s_l = rowdot(Pa, pu, Qa, los); s_w = rowdot(Pa, pu, Qa, win)     # partners at their CURRENT values (Jacobi)
        Bt = (sp.csr_matrix((pw * (1.0 + s_l), (win, pu)), shape=(NI, NU))
              + sp.csr_matrix((pw * (s_w - 1.0), (los, pu)), shape=(NI, NU)) + WTi)
        rhs = np.asarray(Bt @ Pa)
        X = np.linalg.solve(G, rhs[:, :, None])[:, :, 0]
        Xn = damp * Qa + (1.0 - damp) * X
        assert Xn.shape == (NI, KK) and np.isfinite(Xn).all()
        return (Xn[:, :K].copy(), Xn[:, K].copy()) if IBIAS else (Xn, bi)

    def loss(P, Q, bi):
        m = rowdot(P, pu, Q, win) - rowdot(P, pu, Q, los) + bi[win] - bi[los]
        lp = float((pw * (m - 1.0) ** 2).sum()); acc = float((pw * (m > 0)).sum() / pw.sum())
        pa = rowdot(P, Ua, Q, Ia) + bi[Ia]; la = float((Wa * (pa - Ta) ** 2).sum())
        reg = LAM * float((P ** 2).sum() + (Q ** 2).sum() + (bi ** 2).sum())
        return lp + la + reg, lp, la, acc

    if probe:
        pu_pool, pi_pool = r_user[ri], r_item[ri]

    damp = DAMP; prev = None
    for s in range(SW):
        P, _, _ = user_step(Q, bi)
        if probe and s == 0:
            report(f"raw {TAG} init dotb", rowdot(P, pu_pool, Q, pi_pool) + bi[pi_pool])
        Q, bi = item_step(P, Q, bi, damp)
        L, lp, la, acc = loss(P, Q, bi)
        log(f"  sweep {s + 1}/{SW}: obj {L:.1f} (pairs {lp:.1f}, abs {la:.1f}) pair-acc {acc:.4f} damp {damp:.1f} "
            f"mean|p| {np.linalg.norm(P, axis=1).mean():.4f} mean|q| {np.linalg.norm(Q, axis=1).mean():.4f} sd(b) {bi.std():.4f}")
        if prev is not None and L > 1.01 * prev and damp < 0.9:
            damp = min(0.9, damp + 0.2); log(f"  objective rose; Jacobi damping -> {damp:.1f}")
        prev = L
        if probe and (s % 5 == 4 or s == SW - 1):
            P2, _, _ = user_step(Q, bi)
            report(f"raw {TAG} sweep {s + 1} dotb", rowdot(P2, pu_pool, Q, pi_pool) + bi[pi_pool])
    P, G, b = user_step(Q, bi)          # final users + their normal matrices against the final Q
    assert np.isfinite(P).all() and np.isfinite(Q).all() and np.isfinite(bi).all()
    log(f"fit cut {cut}: pairs {npair} K {K} LAM {LAM} WH {WH} NOCLK {NOCLK} IBIAS {IBIAS} PNORM {PNORM} SW {SW} INIT {INIT}")
    return dict(P=P.astype(np.float32), Q=Q.astype(np.float32), bi=bi.astype(np.float32), G=G.astype(np.float32),
                b=b.astype(np.float32), hpos=O["hpos"], cnt=O["cnt"], cut=cut)


def event_features(F, evs):
    """columns for the 10 rows of each event in evs (order: ev_rows[evs].ravel()). fold-in uses the event's own history
    with cut <= h_ts < e_ts as absolute rows at WH (a no-op with HCUT=1); history columns use the event's own history
    (h_ts < cut with HCUT=1, else h_ts < e_ts)."""
    P, Q, bi, G, b, cut = F["P"], F["Q"], F["bi"], F["G"], F["b"], F["cut"]
    assert (e_ts[evs] >= cut).all(), "a scored slate is inside the fit window"
    qn = Q / (np.linalg.norm(Q, axis=1, keepdims=True) + 1e-6)
    Zq = (Q[:, :, None] * Q[:, None, :]).reshape(NI, -1) if not HCUT else None   # only the fold-in (HCUT=0) needs it
    cn = F["cnt"]
    i_ctr = (cn["i_rclk"] + 0.5) / (cn["i_rimp"] + 8); i_wfrac = (cn["i_win"] + 0.5) / (cn["i_win"] + cn["i_los"] + 1)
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
        # fold-in: own post-cutoff history clicks not already a pre-cutoff history pair, as absolute rows at WH
        m = hts >= cut
        key = np.unique(he[m].astype(np.int64) * NI + hit[m]); fe = (key // NI).astype(np.int64); fi = (key % NI).astype(np.int32)
        newp = ~np.isin(u[fe].astype(np.int64) * NI + fi, F["hpos"]); fe, fi = fe[newp], fi[newp]
        Ge = G[u].copy(); be = b[u].copy()
        if len(fe):
            Se = sp.csr_matrix((WH * np.ones(len(fe)), (fe, fi)), shape=(nE, NI))
            Ge += np.asarray(Se @ Zq).reshape(nE, K, K).astype(np.float32)
            be += np.asarray(Se @ ((1.0 - bi)[:, None] * Q)).astype(np.float32)
        pf = np.linalg.solve(Ge, be[:, :, None])[:, :, 0]
        nf = np.bincount(fe, minlength=nE)
        pu = P[u]; q = Q[it]
        c = {}
        c["dot0"] = (pu[er] * q).sum(1); c["dotf"] = (pf[er] * q).sum(1)
        c["bi"] = bi[it]; c["dotb"] = c["dotf"] + c["bi"]            # the raw pairwise score
        pfn = pf / (np.linalg.norm(pf, axis=1, keepdims=True) + 1e-6)
        c["cosf"] = (pfn[er] * qn[it]).sum(1)
        Gi = np.linalg.inv(Ge)
        q3 = q.reshape(nE, 10, K); c["pvar"] = np.einsum("ejk,ekl,ejl->ej", q3, Gi, q3).ravel()
        c["pnorm"] = np.linalg.norm(pf, axis=1)[er]; c["qnorm"] = np.linalg.norm(q, axis=1)
        c["dot_ucb"] = c["dotb"] + np.sqrt(np.maximum(c["pvar"], 0))
        c["nfold"] = nf[er].astype(np.float32)
        # expected margin vs the strongest OTHER item of the slate (dotb_dmean below = margin vs the slate mean)
        M = c["dotb"].reshape(nE, 10).astype(np.float64); srt = np.sort(M, 1)
        oth = np.where(M == srt[:, -1:], srt[:, -2:-1], srt[:, -1:]); c["marg_oth"] = (M - oth).ravel()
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
        for nm in ("u_clk", "u_skip", "u_hist", "u_npair"):
            c[nm] = cn[nm][u][er]
        for nm in ("i_win", "i_los", "i_hist", "i_rimp"):
            c[nm] = cn[nm][it]
        c["i_ctr"] = i_ctr[it]; c["i_wfrac"] = i_wfrac[it]
        c["e_tb"] = e_tb[E][er]; c["e_dt"] = e_dt[E][er]
        # slate-relative versions (the row's own slate only)
        for nm in ["dotb", "dotf", "cosf", "bi", "hmean_cos", "hmax_cos", "dot_ucb", "pvar", "last_cos", "i_ctr", "i_wfrac", "qnorm"]:
            M = c[nm].reshape(nE, 10).astype(np.float64)
            c[nm + "_dmax"] = (M - M.max(1, keepdims=True)).ravel()
            c[nm + "_dmean"] = (M - M.mean(1, keepdims=True)).ravel()
            c[nm + "_rk"] = (rankdata(M, axis=1) / 10).ravel()
            if nm in ("dotb", "dotf", "cosf", "dot_ucb"):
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


log(f"L8 MODE {MODE} SMOKE {SMOKE} TAG {TAG} OUTN {OUTN} PCH {PCH}")

if MODE == "head":
    import lightgbm as lgb
    assert e_ts[pev].min() >= C4, "pool events must be at/after the VAL_DAY=4 cutoff"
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
    F4 = fit(C4, probe=True)
    Xva, _, rows_va = event_features(F4, pev); del F4
    yva = r_click[rows_va]
    assert (to_pool(rows_va, yva) == y).all(), "pool labels misaligned"
    raw = {}
    for nm in ("dot0", "dotf", "dotb", "cosf", "marg_oth"):
        raw[nm] = to_pool(rows_va, Xva[:, names.index(nm)].astype(np.float64)); report(f"raw {TAG} {nm}", raw[nm])
    prm = lgb_params()
    NR = int(os.environ.get("NR", 20 if SMOKE else 600)); preds = []
    for sd in range(int(os.environ.get("NSEED", 1))):
        prm["seed"] = sd
        bst = lgb.train(prm, lgb.Dataset(Xtr, ytr, feature_name=names), NR)
        preds.append(bst.predict(Xva)); log(f"seed {sd} val AUC (own rows) {roc_auc_score(yva, preds[-1]):.5f}")
    pv = np.mean(preds, 0)
    imp = sorted(zip(bst.feature_importance("gain"), names), reverse=True)[:15]
    log("top gain: " + ", ".join(f"{n} {g:.0f}" for g, n in imp))
    sv = to_pool(rows_va, pv)
    assert sv.shape == (len(ri),) and np.isfinite(sv).all()
    report(f"L8 head {TAG}", sv)
    np.save(f"{D}/{OUTN}_va.npy", sv); np.save(f"{D}/{OUTN}_Rva.npy", ri); np.save(f"{D}/{OUTN}_raw_va.npy", raw["dotb"])
    log(f"saved {D}/{OUTN}_va.npy, {OUTN}_raw_va.npy, rows {D}/{OUTN}_Rva.npy ({len(ri)} rows)")

if MODE == "final":
    # Eval scores at the 27 Jan cutoff, as mg_l1_sals.py MODE=final: eval events appended to the train arrays (shared
    # vocab); fit(C7) reads only slates with e_ts < C7 (train events only, asserted in build_obs) and h_ts < C7 history,
    # so the appended eval rows (all >= C7, dummy r_click 0) never enter a fit; event_features then scores them.
    import lightgbm as lgb
    ev = np.load(f"{D}/eval.npz", allow_pickle=False)
    nEt, nRt, nHt = len(e_user), len(r_ev), len(h_item)
    assert nEt == NTR_EV and ev["e_ts"].min() >= C7 and e_ts.max() < C7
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
    for suf, val in (("", np.mean(preds, 0)), ("_raw", Xev[:, names.index("dotb")])):
        pe = np.full(nRev, np.nan); pe[rows_ev - nRt] = val             # eval.npz row order
        if not SMOKE:
            assert len(pe) == 529390 and np.isfinite(pe).all()
        else:
            assert np.isfinite(pe[rows_ev - nRt]).all()
        np.save(f"{D}/l1/{OUTN}{suf}_ev.npy", pe)
    if not SMOKE:
        np.save(f"{D}/l1/mg_l8_Rev.npy", np.arange(nRev))
    log(f"saved {D}/l1/{OUTN}_ev.npy (+ _raw_ev; eval.npz row order) + mg_l8_Rev.npy")
