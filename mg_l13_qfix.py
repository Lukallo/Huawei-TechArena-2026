"""loop-magpie L13: where does L1's decorrelation live? Production sphere-8 items with L1's signed-ridge USERS (arm U),
and the dual: L1's items with the team's Rocchio user (arm I). Copied from mg_l1_sals.py (same data load, fit, columns,
LightGBM head, MODE=head/final, output conventions); the only new pieces are the fixed-Q fit and the Rocchio user.

  Arm U (QFIX): at cutoff c, Q = the production sphere-8 item vectors fitted at c, FIXED: the box's J1 prep output
      $DATA_DIR/sphfit_c{c}_k{QK}_lw.npy (50,000 x 8 unit rows; box/drivers/prep.sh -> build_ft.py + sphfit.py with the
      companion-rate leak fix; c = T0 + d * 86400, T0 = 1737331200, days 1..7). One closed-form user solve
      p_u = (sum_i w_ui q_i q_i' + LAM I)^-1 sum_i w_ui t_ui q_i  (t = +1 clicks, -A skips at weight WS), no item update,
      then L1's event_features (fold-in, pvar, history cos, counts, slate-relative) and L1's head, K = 8.
  Arm I (raw only): L1's own fit (SVD init, K16, WS 0.1, LAM 3, 20 sweeps = JOB-magpie-1 config), user replaced by the
      Rocchio rule on the unit item vectors: mean of clicked qn - 0.8 * ns/(ns+50) * mean of skipped qn (same click/skip
      pair lists as the ridge fit), score = cos.

  MODE=raw   : decision report at the VAL_DAY=4 cutoff, both arms plus the two remaining cells of the 2x2
               {items: production sphere-8, L1 signed ALS} x {user: ridge, Rocchio}: within-AUC, AUC, within Spearman
               vs the r6_rg blend and rglgb, and the pairwise within-Spearman matrix of the cells. Writes
               data/<OUTN>_{U,I,L1,P}_rawcos_va.npy, data/<OUTN>_U_rawdot_va.npy, data/<OUTN>_Rva.npy (pool va_rowidx order).
               (U = prod items + ridge user = arm U; I = L1 items + Rocchio = arm I; L1 = L1 raw; P = prod items + Rocchio
               = the team's own raw rule, control.)  OUTN default mg_l13.
  MODE=head  : arm U head: fixed-Q fits at the TRDAYS cutoffs (train frames: events in [c, c + 1 day)) and at day 4 (pool
               rows). Writes data/<OUTN>_va.npy (head), data/<OUTN>_rawdot_va.npy, data/<OUTN>_rawcos_va.npy and
               data/<OUTN>_Rva.npy (= pool va_rowidx; all in that order). OUTN default mg_l13u. Env L1VA (optional): a
               pool-order L1 file (e.g. data/mg_l1b_va.npy) to also report the head's within Spearman against it.
  MODE=final : arm U eval scores at the 27 Jan cutoff (eval events appended, as mg_l1_sals.py); frames TRDAYS (default
               1..6). Writes data/l1/<OUTN>_ev.npy (+ _rawdot_ev, _rawcos_ev) in eval.npz row order and
               data/l1/mg_l13_Rev.npy (= arange(529390)).
  SMOKE=1    : tiny end-to-end run (L1 fit K 8 / 2 sweeps, 1 train day, a few thousand events, 20 rounds); outputs get a
               _smoke suffix and cover only the subset (not gateable). The sphfit provenance check still runs.
  env: POOL, DATA_DIR, MODE, QK (24; 16 if only K16 prep exists), QFIX (path template with {c}), BOX (box repo root, for
       the provenance check), SPHCHECK (1; 0 skips the prep-log check, prints a warning), PREPLOG (template with {k},{d}),
       K, A, LAM, WS, SW, INIT (L1 fit for MODE=raw), HCUT, TRDAYS, NR, NSEED, NT, OUTN, L1VA
Leak: every fit at cutoff c reads train impressions/labels with e_ts < c and history entries with h_ts < c only. The
fixed Q at c is the file named with that exact c: build_ft.py fine-tunes from the click-log SVD of clicks with L_ts < c
and clicked train events with e_ts < c; sphfit.py (leak-fixed, claude-dev 92ef594) trains on events with e_ts < c, logged
clicks with L_ts < c, warm-up clicks with r_ts < c and companion rates from impressions with r_ts < c, early-stops on a
dev split of pre-c events (the post-c within-AUC it prints is a log line, not used). The click log includes eval users'
history entries, but only those with h_ts < c (real clicks before the cutoff). A row's own history enters only its own
fold-in / history columns (HCUT=1: h_ts < c); head frames at c' use the c' fit and the c' file; slate-relative columns use
only the row's own 10 candidates; eval labels do not exist (dummy zeros, never read).
"""
import os, re, time
import numpy as np
import scipy.sparse as sp
from scipy.stats import rankdata
from sklearn.metrics import roc_auc_score

SMOKE = int(os.environ.get("SMOKE", 0))
D = os.environ.get("DATA_DIR", "data"); C4 = 1737676800; C3 = C4 - 86400; C7 = C4 + 3 * 86400; T0 = C4 - 4 * 86400
MODE = os.environ.get("MODE", "head")
K = int(os.environ.get("K", 8 if SMOKE else 16)); A = float(os.environ.get("A", 0.3)); LAM = float(os.environ.get("LAM", 3.0))
WS = float(os.environ.get("WS", 0.1)); SW = int(os.environ.get("SW", 2 if SMOKE else 20)); BIAS = int(os.environ.get("BIAS", 0))
HCUT = int(os.environ.get("HCUT", 1)); INIT = os.environ.get("INIT", "svd")
QK = int(os.environ.get("QK", 24)); QFIX = os.environ.get("QFIX", f"{D}/sphfit_c{{c}}_k{QK}_lw.npy")
BOX = os.environ.get("BOX", ""); SPHCHECK = int(os.environ.get("SPHCHECK", 1))
PREPLOG = os.environ.get("PREPLOG", os.path.join(BOX, "box/logs/prep_data_k{k}_d{d}.log"))
ROC_ALPHA, ROC_SHRINK = 0.8, 50.0
TAG = os.environ.get("TAG", f"qfixK{QK}_A{A}_L{LAM}_W{WS}")
OUTN = os.environ.get("OUTN", "mg_l13" if MODE == "raw" else "mg_l13u") + ("_smoke" if SMOKE else "")
NS_POOL, NS_TR = 2000, 3000   # SMOKE: pool events scored, train events per frame
assert MODE in ("raw", "head", "final"), MODE
assert HCUT == 1, "HCUT=1 only (pool/eval rows carry no post-cutoff history)"
t0 = time.time()


def log(*a):
    print(*a, f"[{time.time()-t0:.0f}s]", flush=True)


# ---------------------------------------------------------------- fail fast: production sphere-8 files + provenance
def qfix_path(c):
    assert (c - T0) % 86400 == 0 and 1 <= (c - T0) // 86400 <= 7, f"cutoff {c} is not a whole day 1..7"
    return QFIX.format(c=int(c))


def check_qfix(days):
    """Every needed file must exist, and (SPHCHECK=1) come from a J1 prep run with the leak-fixed sphfit.py."""
    miss = [qfix_path(T0 + d * 86400) for d in days if not os.path.exists(qfix_path(T0 + d * 86400))]
    if miss:
        raise SystemExit("L13: missing production sphere-8 item files (box J1 output):\n  " + "\n  ".join(miss) +
                         f"\nBuild them on the box (leak-free, claude-dev >= 92ef594): KS=\"{QK}\" DAYS=\"{' '.join(map(str, days))}\" "
                         "P=7 bash box/drivers/prep.sh   (or set QK=16 if only the K16 prep exists, or QFIX=<template with {c}>)")
    if not SPHCHECK:
        log("WARNING SPHCHECK=0: provenance of the sphfit files NOT checked (they must be leak-fixed, fitted before c)")
        return
    if not BOX:
        raise SystemExit("L13: set BOX=<box repo root> (for the sphfit provenance check: <BOX>/sphfit.py and "
                         "<BOX>/box/logs/prep_data_k*_d*.log), or SPHCHECK=0 if you have checked the files yourself")
    sf = os.path.join(BOX, "sphfit.py")
    if not os.path.exists(sf) or "companion rates from impressions before c only" not in open(sf).read():
        raise SystemExit(f"L13: {sf} lacks the companion-rate leak fix (claude-dev 92ef594); refusing")
    for d in days:
        f = qfix_path(T0 + d * 86400); lg = PREPLOG.format(k=QK, d=d); base = os.path.basename(f)
        if not os.path.exists(lg):
            raise SystemExit(f"L13: no prep log {lg} for {f}: the file was not written by box/drivers/prep.sh on this box "
                             "(prep skips files that already exist, so a file copied in from elsewhere, e.g. the pre-fix "
                             "28 Oct laptop files, has no log). Move it aside and rerun prep.sh, or SPHCHECK=0 if verified")
        txt = open(lg, errors="replace").read()
        if not re.search(r"saved \S*" + re.escape(base), txt) or f"sphfit c={T0 + d * 86400} K={QK}" not in txt:
            raise SystemExit(f"L13: prep log {lg} does not record sphfit saving {base} at c={T0 + d * 86400} K={QK}")
        if abs(os.path.getmtime(f) - os.path.getmtime(lg)) > 900:
            raise SystemExit(f"L13: {f} mtime differs from its prep log {lg} by > 15 min: not the file that run wrote")
    log(f"sphfit provenance OK for days {days} (K{QK}, prep logs + leak-fixed {sf})")


if MODE == "raw":
    NEED_DAYS = [4]
elif MODE == "head":
    NEED_DAYS = sorted(set([int(x) for x in os.environ.get("TRDAYS", "3" if SMOKE else "1,2,3").split(",")] + [4]))
else:
    NEED_DAYS = sorted(set([int(x) for x in os.environ.get("TRDAYS", "6" if SMOKE else "1,2,3,4,5,6").split(",")] + [7]))
check_qfix(NEED_DAYS)

# ---------------------------------------------------------------- data (as mg_l1_sals.py)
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
l1va = None
if os.environ.get("L1VA"):
    l1va = np.load(os.environ["L1VA"]); assert len(l1va) == len(ri), "L1VA must be in pool va_rowidx order"
if SMOKE:
    ri, y, blend, rg = ri[:NS_POOL * 10], y[:NS_POOL * 10], blend[:NS_POOL * 10], rg[:NS_POOL * 10]
    l1va = None if l1va is None else l1va[:NS_POOL * 10]
ev_of_h = np.repeat(np.arange(len(e_user)), np.diff(h_off)).astype(np.int32); hu = e_user[ev_of_h]
ord_ev = np.argsort(r_ev, kind="stable"); ev_rows = ord_ev.reshape(-1, 10)   # ev_rows[e] = the 10 train rows of event e
assert (r_ev[ev_rows] == np.arange(len(e_user))[:, None]).all()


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
    extra = f" vs L1VA {within_spearman(s, l1va):.4f}" if l1va is not None else ""
    log(f"{name:34s} AUC {roc_auc_score(y, s):.5f} within-AUC {within_auc(s):.4f} | within Spearman vs blend "
        f"{within_spearman(s, blend):.4f} vs rglgb {within_spearman(s, rg):.4f}{extra}")


def load_qfix(cut):
    f = qfix_path(cut)
    Q = np.load(f).astype(np.float32)
    assert Q.shape == (NI, 8), f"{f}: shape {Q.shape}, expected ({NI}, 8)"
    nr = np.linalg.norm(Q, axis=1)
    assert np.isfinite(Q).all() and np.abs(nr - 1).max() < 1e-3, f"{f}: not unit sphere-8 rows (norm range {nr.min()}-{nr.max()})"
    return Q, f


def fit(cut, qfix=False, seed=0):
    """signed observed-only ridge fit at cutoff `cut`. qfix=False: L1's ALS (K, INIT, SW sweeps). qfix=True: Q = the
    production sphere-8 file for this cutoff, FIXED; one closed-form user solve, no item update. Returns L1's dict."""
    pre_row = (e_ts < cut)[r_ev]
    cu, ci, cc = r_user[pre_row], r_item[pre_row], r_click[pre_row]
    hk = h_ts < cut
    pos = np.unique(np.concatenate([hu[hk].astype(np.int64) * NI + h_item[hk], cu[cc == 1].astype(np.int64) * NI + ci[cc == 1]]))
    skp = np.unique(cu[cc == 0].astype(np.int64) * NI + ci[cc == 0]); skp = skp[~np.isin(skp, pos)]
    U = np.concatenate([pos // NI, skp // NI]).astype(np.int32); I = np.concatenate([pos % NI, skp % NI]).astype(np.int32)
    T = np.concatenate([np.ones(len(pos)), -A * np.ones(len(skp))])
    Wt = np.concatenate([np.ones(len(pos)), WS * np.ones(len(skp))])
    Wu = sp.csr_matrix((Wt, (U, I)), shape=(NU, NI)); WTu = sp.csr_matrix((Wt * T, (U, I)), shape=(NU, NI))
    rng = np.random.default_rng(seed)
    bias = 0 if qfix else BIAS

    def solve(Wm, WTm, F, n):
        Z = (F[:, :, None] * F[:, None, :]).reshape(len(F), -1)
        G = np.asarray(Wm @ Z).reshape(n, F.shape[1], F.shape[1]); b = np.asarray(WTm @ F)
        G[:, np.arange(F.shape[1]), np.arange(F.shape[1])] += LAM
        return np.linalg.solve(G, b[:, :, None])[:, :, 0], G, b

    if qfix:
        Q, src = load_qfix(cut); Kf = Q.shape[1]; bi = np.zeros(NI); bu = np.zeros(NU)
        P, G, b = solve(Wu, WTu, Q.astype(np.float64), NU)        # the only solve: users against the fixed Q
        how = f"FIXED Q {src}"
    else:
        Kf = K; Wi = Wu.T.tocsr(); WTi = WTu.T.tocsr()
        Q = rng.normal(0, 0.1, (NI, K)); bi = np.zeros(NI); P = np.zeros((NU, K)); bu = np.zeros(NU)
        if INIT == "svd":  # warm start from the truncated SVD of the signed (w*t) matrix
            from scipy.sparse.linalg import svds
            _, sv, vt = svds(WTu.astype(np.float64), k=K, random_state=seed)
            Q = vt.T * np.sqrt(sv)[None, :] + rng.normal(0, 1e-3, (NI, K))
        for s in range(SW):
            if bias:
                Wb = WTu - Wu.multiply(bi[None, :]).tocsr()
                X, G, b = solve(Wu, Wb, np.hstack([Q, np.ones((NI, 1))]), NU); P, bu = X[:, :K], X[:, K]
                Wb = WTi - Wi.multiply(bu[None, :]).tocsr()
                X, _, _ = solve(Wi, Wb, np.hstack([P, np.ones((NU, 1))]), NI); Q, bi = X[:, :K], X[:, K]
            else:
                P, G, b = solve(Wu, WTu, Q, NU)
                Q, _, _ = solve(Wi, WTi, P, NI)
        if bias:
            Wb = WTu - Wu.multiply(bi[None, :]).tocsr()
            X, G, b = solve(Wu, Wb, np.hstack([Q, np.ones((NI, 1))]), NU); P, bu = X[:, :K], X[:, K]
        else:
            P, G, b = solve(Wu, WTu, Q, NU)
        how = f"L1 ALS K {K} INIT {INIT} SW {SW} BIAS {bias}"
    cnt = dict(u_clk=np.bincount(pos // NI, minlength=NU), u_skip=np.bincount(skp // NI, minlength=NU),
               i_clk=np.bincount(pos % NI, minlength=NI), i_skip=np.bincount(skp % NI, minlength=NI),
               i_rclk=np.bincount(ci[cc == 1], minlength=NI), i_rimp=np.bincount(ci, minlength=NI),
               i_hist=np.bincount(h_item[hk], minlength=NI))
    log(f"fit cut {cut}: obs {len(U)} (pos {len(pos)}, skip {len(skp)}) A {A} LAM {LAM} WS {WS} | {how}")
    return dict(P=P.astype(np.float32), Q=Q.astype(np.float32), G=G.astype(np.float32), b=b.astype(np.float32),
                bu=bu, bi=bi, pos=pos, skp=skp, cnt=cnt, cut=cut, bias=bias)


def event_features(F, evs, raw_only=False):
    """mg_l1_sals.event_features, with K and BIAS taken from the fit (K = 8 for the fixed production Q)."""
    P, Q, G, b, cut, bias = F["P"], F["Q"], F["G"], F["b"], F["cut"], F["bias"]
    Kf = P.shape[1]
    qn = Q / (np.linalg.norm(Q, axis=1, keepdims=True) + 1e-6)
    KK = G.shape[1]
    Qa = np.hstack([Q, np.ones((NI, 1), np.float32)]) if bias else Q
    Za = (Qa[:, :, None] * Qa[:, None, :]).reshape(NI, -1)
    out = []
    for s in range(0, len(evs), 20000):
        E = evs[s:s + 20000]; nE = len(E); u = e_user[E]
        rows = ev_rows[E].ravel(); it = r_item[rows]; er = np.repeat(np.arange(nE), 10)
        lo, hi = h_off[E], h_off[E + 1]; ln = hi - lo
        hidx = np.concatenate([np.arange(a, c) for a, c in zip(lo, hi)]) if ln.sum() else np.zeros(0, np.int64)
        he = np.repeat(np.arange(nE), ln); hit = h_item[hidx]; hts = h_ts[hidx]
        if HCUT:
            keep = hts < cut
            he, hit, hts = he[keep], hit[keep], hts[keep]; ln = np.bincount(he, minlength=nE)
        m = hts >= cut
        key = np.unique(he[m].astype(np.int64) * NI + hit[m]); fe = (key // NI).astype(np.int64); fi = (key % NI).astype(np.int32)
        fcode = u[fe].astype(np.int64) * NI + fi
        newp = ~np.isin(fcode, F["pos"]); fe, fi, fcode = fe[newp], fi[newp], fcode[newp]
        wasskip = np.isin(fcode, F["skp"]).astype(np.float64)
        wq = np.ones(len(fe)) - WS * wasskip; wt = np.ones(len(fe)) + WS * A * wasskip
        Se = sp.csr_matrix((wq, (fe, fi)), shape=(nE, NI)); Te = sp.csr_matrix((wt, (fe, fi)), shape=(nE, NI))
        Ge = G[u] + np.asarray(Se @ Za).reshape(nE, KK, KK).astype(np.float32)
        be = b[u] + np.asarray(Te @ Qa).astype(np.float32)
        if bias:
            be = be - np.asarray(Se @ (F["bi"][:, None] * Qa)).astype(np.float32)
        pe = np.linalg.solve(Ge, be[:, :, None])[:, :, 0]
        nf = np.bincount(fe, minlength=nE)
        pu, pf = P[u], pe[:, :Kf]
        q = Q[it]
        c = {}
        c["dot0"] = (pu[er] * q).sum(1); c["dotf"] = (pf[er] * q).sum(1)
        pfn = pf / (np.linalg.norm(pf, axis=1, keepdims=True) + 1e-6)
        c["cosf"] = (pfn[er] * qn[it]).sum(1)
        if bias:
            c["bi"] = F["bi"][it]; c["dotf_b"] = c["dotf"] + c["bi"]
        if raw_only:
            out.append(c); continue
        Gi = np.linalg.inv(Ge)
        qa = Qa[it]
        q3 = qa.reshape(nE, 10, -1); c["pvar"] = np.einsum("ejk,ekl,ejl->ej", q3, Gi, q3).ravel()
        c["pnorm"] = np.linalg.norm(pf, axis=1)[er]; c["qnorm"] = np.linalg.norm(Q[it], axis=1)
        c["dot_ucb"] = c["dotf"] + np.sqrt(np.maximum(c["pvar"], 0))
        c["nfold"] = nf[er].astype(np.float32)
        hs = np.zeros((nE, Kf), np.float32); np.add.at(hs, he, qn[hit])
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
            rr = np.repeat(rj, ln)
            cs = (qn[it[rr]] * qn[hit]).sum(1)
            np.maximum.at(mx, rr, cs); np.add.at(sm, rr, cs); np.add.at(same, rr, (it[rr] == hit).astype(np.float32))
        c["hmax_cos"] = np.where(ln[er] > 0, mx, 0); c["hmean_cos2"] = sm / np.maximum(ln[er], 1); c["h_same"] = same
        cn = F["cnt"]
        c["u_clk"] = cn["u_clk"][u][er]; c["u_skip"] = cn["u_skip"][u][er]
        c["i_clk"] = cn["i_clk"][it]; c["i_skip"] = cn["i_skip"][it]; c["i_hist"] = cn["i_hist"][it]
        c["i_rimp"] = cn["i_rimp"][it]; c["i_ctr"] = (cn["i_rclk"][it] + 0.5) / (cn["i_rimp"][it] + 8)
        c["e_tb"] = e_tb[E][er]; c["e_dt"] = e_dt[E][er]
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
    assert X.shape == (len(rows), len(names)) and np.isfinite(X).all()
    return X, names, rows


def rocchio_cos(F, evs):
    """Team user rule on the fit's unit item vectors, from the same pre-cutoff click / skip pair lists:
    r_u = mean_{clicked} qn - 0.8 * ns/(ns+50) * mean_{skipped} qn; score cos(r_u, qn_item). Rows as event_features."""
    Q = F["Q"]; qn = (Q / (np.linalg.norm(Q, axis=1, keepdims=True) + 1e-6)).astype(np.float32)
    pos, skp = F["pos"], F["skp"]
    Mp = sp.csr_matrix((np.ones(len(pos), np.float32), (pos // NI, pos % NI)), shape=(NU, NI))
    Ms = sp.csr_matrix((np.ones(len(skp), np.float32), (skp // NI, skp % NI)), shape=(NU, NI))
    npos = np.bincount(pos // NI, minlength=NU).astype(np.float32); nsk = np.bincount(skp // NI, minlength=NU).astype(np.float32)
    R = np.asarray(Mp @ qn) / np.maximum(npos, 1)[:, None] \
        - ROC_ALPHA * (nsk / (nsk + ROC_SHRINK))[:, None] * np.asarray(Ms @ qn) / np.maximum(nsk, 1)[:, None]
    R = R / (np.linalg.norm(R, axis=1, keepdims=True) + 1e-6)
    rows = ev_rows[evs].ravel()
    s = (R[r_user[rows]] * qn[r_item[rows]]).sum(1).astype(np.float64)
    assert np.isfinite(s).all()
    return rows, s      # (rows, scores): the argument order of to_pool


def pick(evs, n, seed=0):
    """SMOKE: a sorted random subset of n events."""
    if not SMOKE or len(evs) <= n:
        return evs
    return np.sort(np.random.default_rng(seed).choice(evs, n, replace=False))


def lgb_params():
    return dict(objective="binary", learning_rate=0.05, num_leaves=63, min_data_in_leaf=20 if SMOKE else 200,
                feature_fraction=0.8, bagging_fraction=0.8, bagging_freq=1, lambda_l2=1.0, verbose=-1,
                num_threads=int(os.environ.get("NT", 6)))


pev = r_ev[ri[::10]]


def to_pool(Xrows, vals):
    pos = {r: i for i, r in enumerate(Xrows.tolist())}
    out = vals[np.array([pos[r] for r in ri.tolist()])]
    assert len(out) == len(ri)
    return out


log(f"L13 MODE {MODE} SMOKE {SMOKE} TAG {TAG} OUTN {OUTN} QFIX {QFIX} days {NEED_DAYS}")

if MODE == "raw":
    FU = fit(C4, qfix=True)
    XU, nU, rowsU = event_features(FU, pev, raw_only=True)
    FL = fit(C4)
    XL, nL, rowsL = event_features(FL, pev, raw_only=True)
    cells = {"U": to_pool(rowsU, XU[:, nU.index("cosf")].astype(np.float64)),       # prod items + ridge user (arm U)
             "I": to_pool(*rocchio_cos(FL, pev)),                                     # L1 items + Rocchio (arm I)
             "L1": to_pool(rowsL, XL[:, nL.index("cosf")].astype(np.float64)),       # L1 items + ridge (L1 raw)
             "P": to_pool(*rocchio_cos(FU, pev))}                                     # prod items + Rocchio (control)
    lab = {"U": "armU prod8+ridge cos", "I": "armI L1items+Rocchio cos", "L1": "L1 raw (L1items+ridge) cos",
           "P": "ctrl prod8+Rocchio cos"}
    udot = to_pool(rowsU, XU[:, nU.index("dotf")].astype(np.float64))
    report("armU prod8+ridge dot", udot)
    for k_ in cells:
        report(lab[k_], cells[k_])
    log("within Spearman between cells (rows: items x user):")
    ks = list(cells)
    for a_ in ks:
        log(f"  {a_:>3s} " + " ".join(f"{b_}:{within_spearman(cells[a_], cells[b_]):.4f}" for b_ in ks))
    log("decision (L13): armU rho_blend <= 0.92 with head >= 0.80 -> ridge user is the lineage, L5 pointless; "
        "armU rho >= 0.95 and armI rho <= 0.90 -> the item basin matters, L5 to the top")
    np.save(f"{D}/{OUTN}_U_rawdot_va.npy", udot)
    for k_ in cells:
        np.save(f"{D}/{OUTN}_{k_}_rawcos_va.npy", cells[k_])
    np.save(f"{D}/{OUTN}_Rva.npy", ri)
    log(f"saved {D}/{OUTN}_{{U,I,L1,P}}_rawcos_va.npy, {OUTN}_U_rawdot_va.npy, rows {D}/{OUTN}_Rva.npy ({len(ri)} rows)")

if MODE == "head":
    import lightgbm as lgb
    Xs, ys = [], []
    for d in [int(x) for x in os.environ.get("TRDAYS", "3" if SMOKE else "1,2,3").split(",")]:
        assert 1 <= d <= 3, "head mode trains on frames strictly before the VAL_DAY=4 cutoff"
        cd = C4 - (4 - d) * 86400
        Fd = fit(cd, qfix=True)
        tr_ev = pick(np.where((e_ts >= cd) & (e_ts < cd + 86400))[0], NS_TR, d)
        Xd, names, rows_tr = event_features(Fd, tr_ev); del Fd
        Xs.append(Xd); ys.append(r_click[rows_tr].astype(np.int8)); log(f"frame day {d}: {len(tr_ev)} events")
    Xtr = np.vstack(Xs); ytr = np.concatenate(ys); del Xs
    log(f"train rows {len(ytr)} ctr {ytr.mean():.4f}, {len(names)} cols")
    F4 = fit(C4, qfix=True)
    Xva, _, rows_va = event_features(F4, pev); del F4
    yva = r_click[rows_va]
    assert (to_pool(rows_va, yva) == y).all(), "pool labels misaligned"
    raw = {}
    for nm in ("dot0", "dotf", "cosf"):
        raw[nm] = to_pool(rows_va, Xva[:, names.index(nm)].astype(np.float64)); report(f"raw armU {nm}", raw[nm])
    prm = lgb_params()
    NR = int(os.environ.get("NR", 20 if SMOKE else 300)); preds = []
    for sd in range(int(os.environ.get("NSEED", 1))):
        prm["seed"] = sd
        bst = lgb.train(prm, lgb.Dataset(Xtr, ytr, feature_name=names), NR)
        preds.append(bst.predict(Xva)); log(f"seed {sd} val AUC (own rows) {roc_auc_score(yva, preds[-1]):.5f}")
    pv = np.mean(preds, 0)
    imp = sorted(zip(bst.feature_importance("gain"), names), reverse=True)[:15]
    log("top gain: " + ", ".join(f"{n} {g:.0f}" for g, n in imp))
    sv = to_pool(rows_va, pv)
    assert sv.shape == (len(ri),) and np.isfinite(sv).all()
    report(f"L13 armU head {TAG}", sv)
    np.save(f"{D}/{OUTN}_va.npy", sv); np.save(f"{D}/{OUTN}_Rva.npy", ri)
    np.save(f"{D}/{OUTN}_rawdot_va.npy", raw["dotf"]); np.save(f"{D}/{OUTN}_rawcos_va.npy", raw["cosf"])
    log(f"saved {D}/{OUTN}_va.npy, {OUTN}_rawdot_va.npy, {OUTN}_rawcos_va.npy, rows {D}/{OUTN}_Rva.npy ({len(ri)} rows)")

if MODE == "final":
    # as mg_l1_sals.py MODE=final: eval events appended to the train arrays; fit(C7) reads only e_ts < C7 / h_ts < C7 and
    # the day-7 sphfit file (fitted before C7), so the appended eval rows (all >= C7, dummy r_click 0) never enter a fit.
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
        Fd = fit(cd, qfix=True)
        tr_ev = pick(np.where((e_ts >= cd) & (e_ts < min(cd + 86400, C7)))[0], NS_TR, d)
        assert (tr_ev < nEt).all()
        Xd, names, rows_tr = event_features(Fd, tr_ev); del Fd
        Xs.append(Xd); ys.append(r_click[rows_tr].astype(np.int8)); log(f"frame day {d}: {len(tr_ev)} events")
    Xtr = np.vstack(Xs); ytr = np.concatenate(ys); del Xs
    log(f"train rows {len(ytr)} ctr {ytr.mean():.4f}, {len(names)} cols")
    F7 = fit(C7, qfix=True)
    evs = np.arange(nEt, len(e_user))
    if SMOKE:
        evs = evs[:NS_POOL]
    Xev, _, rows_ev = event_features(F7, evs); del F7
    prm = lgb_params()
    NR = int(os.environ.get("NR", 20 if SMOKE else 600)); preds = []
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
        np.save(f"{D}/l1/mg_l13_Rev.npy", np.arange(nRev))
    log(f"saved {D}/l1/{OUTN}_ev.npy (+ _rawdot_ev, _rawcos_ev; eval.npz row order) + mg_l13_Rev.npy; "
        f"eval mean rank {np.nanmean(np.load(f'{D}/l1/{OUTN}_ev.npy')):.4f}")
