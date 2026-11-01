"""loop-magpie L6: L1 variance bag. Many random-init signed observed-only ALS fits (SEEDS x KS) per cutoff, per-fit columns
averaged across fits (mean + sd) plus every fit's own cos column, then a LightGBM bag head and an 11-way MNL net head on
the same matrix. Self-contained (fit copied from mg_l1_sals.py / mg_l2_mnl_box.py, BIAS=0, HCUT=1); does not import them.

Per cutoff c and fit (seed s, rank k): ridge ALS on the observed pre-cutoff cells only (clicks +1 weight 1, skips -A weight
WS(k), LAM ridge, SW sweeps, random init N(0, 0.1) from seed (s, k)). Per-fit row columns (fit-intrinsic scaling so fits with
different k average on one scale; rP / rQ = rms norm of the nonzero user / item vectors of THAT fit):
  dotf = p.q / (rP rQ), cosf, pvar = q' G_u^-1 q * LAM / rQ^2, pnorm = |p| / rP, qnorm = |q| / rQ,
  hmean_cos, hmax_cos, last_cos (row item vs the event's own history before c, normalised q).
Bag columns: <col>_m and <col>_sd across fits (16), cosf_k<k>s<s> per fit, fit-free context (own-history length, last-click
age, repeat count, click/skip/impression counts before c, i_ctr, e_tb, e_dt), slate-relative versions (dmax/dmean/rk, plus
sm/lse for dotf_m and cosf_m) over the row's own 10-item slate.
Heads: LightGBM NSEED seeds x NR rounds (lr LR, leaves LEAVES, min_data MINDATA); MNL (MNL=1): row utility = MLP(2 x MNL_H)
on standardised signed-log columns, no-click logit = MLP on the event mean/max of the rows, 11-way cross-entropy,
Adam MNL_LR, MNL_EP epochs, MNL_SEEDS seeds; score = log 11-way click probability.

  MODE=head : fits at the cutoffs of TRDAYS (frames: events in [c, c + 1 day), targets r_click) and at VAL_DAY=4 (pool
              rows). Writes data/<OUTN>_va.npy (LightGBM), data/<OUTN>mnl_va.npy (MNL), data/<OUTN>_rawcos_va.npy (bag
              mean cos), all in pool va_rowidx order, and data/<OUTN>_Rva.npy (= va_rowidx).
  MODE=final: eval events appended to the train arrays (as mg_l1_sals.py MODE=final); frames TRDAYS (default 1..6), scoring
              cutoff 27 Jan. Writes data/l1/<OUTN>_ev.npy, data/l1/<OUTN>mnl_ev.npy, data/l1/<OUTN>_rawcos_ev.npy (eval.npz
              row order) and data/l1/mg_l6_Rev.npy (= arange(529390)).
  SMOKE=1   : SMOKE_N (2000) random events per frame and scored set (whole slates; fits use all data), SEEDS 0,1,
              KS 8,12, SW 2, one train day, NR 20, 1 LightGBM seed, MNL 1 epoch; outputs get the suffix _smoke and hold NaN
              outside the subset (not gateable). Minutes.
  env: DATA_DIR, POOL, MODE, SMOKE, SMOKE_N, SEEDS, KS, WSK (k:ws list), WS (default ws), A, LAM, SW, INIT (rand|svd),
       TRDAYS, NR, NSEED, LR, LEAVES, MINDATA, NT (LightGBM / torch threads), NJOBS (parallel fits), FIT_NT (BLAS threads
       per fit process), MNL, MNL_EP, MNL_SEEDS, MNL_LR, MNL_H, MNL_BS, OUTN
Leak: every fit at cutoff c reads only impressions/labels of slates with e_ts < c and history entries with h_ts < c
(asserted). A scored row adds only its own 10-item slate and its own history entries with h_ts < c. Head training rows at
cutoff c' use the c' fits; nothing is normalised with statistics of other scored rows (fit-intrinsic scaling only; the MNL
standardisation uses training-frame statistics). Eval events (all >= 27 Jan, asserted) are appended only to be scored;
their dummy labels never enter a fit or a frame (asserted).
"""
import os
E = os.environ.get
SMOKE = int(E("SMOKE", 0))
FIT_NT = int(E("FIT_NT", 2))
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):   # BLAS threads per fit process (set before numpy)
    os.environ.setdefault(_v, str(FIT_NT))
import time
import multiprocessing as mp
import numpy as np
import scipy.sparse as sp
from scipy.special import logsumexp
from scipy.stats import rankdata
from sklearn.metrics import roc_auc_score

D = E("DATA_DIR", "data"); C4 = 1737676800; C7 = C4 + 3 * 86400; DAY = 86400
MODE = E("MODE", "head"); assert MODE in ("head", "final"), MODE
SMOKE_N = int(E("SMOKE_N", 2000))
SEEDS = [int(x) for x in E("SEEDS", "0,1" if SMOKE else "0,1,2,3,4,5,6,7").split(",")]
KS = [int(x) for x in E("KS", "8,12" if SMOKE else "16,24,32").split(",")]
WS0 = float(E("WS", 0.1))
WSK = {int(a): float(b) for a, b in (p.split(":") for p in E("WSK", "16:0.25,24:0.1,32:0.1").split(",") if p)}
A = float(E("A", 0.3)); LAM = float(E("LAM", 3.0)); SW = int(E("SW", 2 if SMOKE else 24)); INIT = E("INIT", "rand")
assert INIT in ("rand", "svd"), INIT
NT = int(E("NT", 16)); NJOBS = int(E("NJOBS", 2 if SMOKE else 24))
NR = int(E("NR", 20 if SMOKE else 900)); NSEED = int(E("NSEED", 1 if SMOKE else 4)); LR = float(E("LR", 0.03))
LEAVES = int(E("LEAVES", 63)); MINDATA = int(E("MINDATA", 20 if SMOKE else 300))
MNL = int(E("MNL", 1)); MNL_EP = int(E("MNL_EP", 1 if SMOKE else 6)); MNL_SEEDS = int(E("MNL_SEEDS", 1 if SMOKE else 2))
MNL_LR = float(E("MNL_LR", 1e-3)); MNL_H = int(E("MNL_H", 128)); MNL_BS = int(E("MNL_BS", 512))
_trd = ("3" if MODE == "head" else "6") if SMOKE else ("1,2,3" if MODE == "head" else "1,2,3,4,5,6")
TRDAYS = [int(x) for x in E("TRDAYS", _trd).split(",")]
OUTN = E("OUTN", "mg_l6") + ("_smoke" if SMOKE else "")
CH = 20000                                     # events per feature chunk
FITS = [(s, k) for k in KS for s in SEEDS]     # bag members, fixed order (column names follow it)
PER_FIT = ["dotf", "cosf", "pvar", "pnorm", "qnorm", "hmean_cos", "hmax_cos", "last_cos"]
assert len(set(FITS)) == len(FITS) and len(FITS) >= 1
t0 = time.time()


def log(*a):
    print(*a, f"[{time.time()-t0:.0f}s]", flush=True)


def ws_of(k):
    return WSK.get(k, WS0)


log(f"L6 MODE {MODE} SMOKE {SMOKE} SEEDS {SEEDS} KS {KS} WS {[ws_of(k) for k in KS]} A {A} LAM {LAM} SW {SW} INIT {INIT} | "
    f"TRDAYS {TRDAYS} NR {NR} NSEED {NSEED} LR {LR} | MNL {MNL} EP {MNL_EP} seeds {MNL_SEEDS} | NJOBS {NJOBS} FIT_NT {FIT_NT} "
    f"NT {NT} OUTN {OUTN}")

# ---------------------------------------------------------------- data
z = np.load(f"{D}/train.npz")
r_ev, r_user, r_item, r_click = z["r_ev"], z["r_user"], z["r_item"], z["r_click"]
e_user, e_ts, e_tb, e_dt, h_off, h_item, h_ts = z["e_user"], z["e_ts"], z["e_tb"], z["e_dt"], z["h_off"], z["h_item"], z["h_ts"]
NU, NI = 54456, 50000
nEt, nRt = len(e_user), len(r_ev)
if MODE == "final":
    # as mg_l1_sals.py MODE=final: eval events appended (shared vocab), dummy labels 0, never inside any fit (e_ts >= C7)
    ev = np.load(f"{D}/eval.npz", allow_pickle=False)
    nHt = len(h_item)
    assert ev["e_ts"].min() >= C7 and e_ts.max() < C7
    r_ev = np.concatenate([r_ev, ev["r_ev"].astype(np.int64) + nEt]); r_user = np.concatenate([r_user, ev["r_user"]])
    r_item = np.concatenate([r_item, ev["r_item"]]); r_click = np.concatenate([r_click, np.zeros(len(ev["r_ev"]), r_click.dtype)])
    e_user = np.concatenate([e_user, ev["e_user"]]); e_ts = np.concatenate([e_ts, ev["e_ts"]])
    e_tb = np.concatenate([e_tb, ev["e_tb"]]); e_dt = np.concatenate([e_dt, ev["e_dt"]])
    h_off = np.concatenate([h_off[:-1], ev["h_off"] + nHt]); h_item = np.concatenate([h_item, ev["h_item"]])
    h_ts = np.concatenate([h_ts, ev["h_ts"]])
nE_all = len(e_user)
ev_of_h = np.repeat(np.arange(nE_all), np.diff(h_off)).astype(np.int64); hu = e_user[ev_of_h]
ord_ev = np.argsort(r_ev, kind="stable"); ev_rows = ord_ev.reshape(-1, 10)   # ev_rows[e] = the 10 rows of event e
assert len(h_off) == nE_all + 1 and len(ev_of_h) == len(h_item) == len(h_ts)
assert ev_rows.shape == (nE_all, 10) and (r_ev[ev_rows] == np.arange(nE_all)[:, None]).all()
assert (e_user[r_ev] == r_user).all()
assert r_user.max() < NU and r_item.max() < NI and h_item.max() < NI and e_user.max() < NU
if MODE == "final":
    assert (ev_rows[nEt:] >= nRt).all() and len(r_ev) - nRt == 529390
rk = lambda v: rankdata(v) / len(v)

# ---------------------------------------------------------------- pool (head mode only)
if MODE == "head":
    PZ = np.load(E("POOL", "C:/Users/luka/magpie_pool/pool_r6_rg.npz"))
    y = PZ["y_va"].astype(np.int8); ri = PZ["va_rowidx"].astype(np.int64)
    W0 = {'tsfx24g': 1, 'mnlx_lsf_k24_seed0': 4, 'mnlx_tsf_k16_seed0': 5, 'mnlx_tsf_k20_seed0': 3, 'mnlx_warm_k12_seed0': 2,
          'tsfxw14g': 1, 'tsfx20g': 2, 'tsfx16g': 8, 'lsfx24g': 6, 'rglgb': 16}
    blend = rk(sum(W0[n] * rk(PZ[f"va_{n}"]) for n in W0)); rg = PZ["va_rglgb"]
    assert len(ri) == 479090 and len(y) == len(ri)
    pev = r_ev[ri[::10]]                                      # pool rows are grouped by event, 10 each
    assert (r_ev[ri].reshape(-1, 10) == pev[:, None]).all() and len(np.unique(pev)) == len(pev)
    assert (r_click[ri] == y).all() and e_ts[pev].min() >= C4


def within_spearman(a, b):
    Ar = rankdata(a.reshape(-1, 10), axis=1); Br = rankdata(b.reshape(-1, 10), axis=1)
    Ar -= Ar.mean(1, keepdims=True); Br -= Br.mean(1, keepdims=True)
    den = np.sqrt((Ar * Ar).sum(1) * (Br * Br).sum(1)); ok = den > 0
    return float(((Ar * Br).sum(1)[ok] / den[ok]).mean())


def within_auc(s, yy):
    S = s.reshape(-1, 10); Y = yy.reshape(-1, 10); has = Y.sum(1) == 1
    S, Y = S[has], Y[has]; pos = (S * Y).sum(1, keepdims=True)
    return float(((S < pos).sum(1) + 0.5 * ((S == pos).sum(1) - 1)).mean() / 9)


def report(name, s, ref=None):
    """pool-order scores; NaN rows (SMOKE subset) are dropped event-wise."""
    m = np.isfinite(s); mm = m.reshape(-1, 10)
    assert (mm.all(1) == mm.any(1)).all(), "partial events in report"
    ss, yy = s[m], y[m]
    txt = (f"{name:30s} AUC {roc_auc_score(yy, ss):.5f} within-AUC {within_auc(ss, yy):.4f} | within Spearman vs blend "
           f"{within_spearman(ss, blend[m]):.4f} vs rglgb {within_spearman(ss, rg[m]):.4f}")
    if ref is not None:
        txt += f" vs bag-cos {within_spearman(ss, ref[m]):.4f}"
    log(txt + (f" (rows {m.sum()})" if not m.all() else ""))


def to_pool(Xrows, vals):
    pos = np.full(len(r_ev), -1, np.int64); pos[Xrows] = np.arange(len(Xrows))
    j = pos[ri]; out = np.full(len(ri), np.nan); ok = j >= 0
    out[ok] = vals[j[ok]]
    if not SMOKE:
        assert ok.all()
    return out


# ---------------------------------------------------------------- signed ALS fit (mg_l1_sals.py fit(), BIAS=0)
def fit(cut, seed, k, ws):
    """signed ALS at cutoff `cut`: impressions/labels with e_ts < cut, history entries with h_ts < cut."""
    pre_row = (e_ts < cut)[r_ev]
    assert not pre_row[nRt:].any(), "eval rows inside a fit"
    cu, ci, cc = r_user[pre_row], r_item[pre_row], r_click[pre_row]
    hk = h_ts < cut
    pos = np.unique(np.concatenate([hu[hk].astype(np.int64) * NI + h_item[hk], cu[cc == 1].astype(np.int64) * NI + ci[cc == 1]]))
    skp = np.unique(cu[cc == 0].astype(np.int64) * NI + ci[cc == 0]); skp = skp[~np.isin(skp, pos)]
    U = np.concatenate([pos // NI, skp // NI]).astype(np.int32); I = np.concatenate([pos % NI, skp % NI]).astype(np.int32)
    T = np.concatenate([np.ones(len(pos)), -A * np.ones(len(skp))])
    Wt = np.concatenate([np.ones(len(pos)), ws * np.ones(len(skp))])
    Wu = sp.csr_matrix((Wt, (U, I)), shape=(NU, NI)); WTu = sp.csr_matrix((Wt * T, (U, I)), shape=(NU, NI))
    Wi = Wu.T.tocsr(); WTi = WTu.T.tocsr()
    rng = np.random.default_rng([seed, k])

    def solve(Wm, WTm, F, n):
        Z = (F[:, :, None] * F[:, None, :]).reshape(len(F), -1)
        G = np.asarray(Wm @ Z).reshape(n, F.shape[1], F.shape[1]); b = np.asarray(WTm @ F)
        G[:, np.arange(F.shape[1]), np.arange(F.shape[1])] += LAM
        return np.linalg.solve(G, b[:, :, None])[:, :, 0], G

    Q = rng.normal(0, 0.1, (NI, k))
    if INIT == "svd":
        from scipy.sparse.linalg import svds
        _, sv, vt = svds(WTu.astype(np.float64), k=k, random_state=seed)
        Q = vt.T * np.sqrt(sv)[None, :] + rng.normal(0, 1e-3, (NI, k))
    for s in range(SW):
        P, _ = solve(Wu, WTu, Q, NU)
        Q, _ = solve(Wi, WTi, P, NI)
    P, G = solve(Wu, WTu, Q, NU)
    assert np.isfinite(P).all() and np.isfinite(Q).all()
    return P.astype(np.float32), Q.astype(np.float32), G.astype(np.float32), len(pos), len(skp)


# ---------------------------------------------------------------- own-history helpers (HCUT=1: h_ts < cut only)
def own_hist(E_, cut):
    nE = len(E_)
    lo, hi = h_off[E_], h_off[E_ + 1]; ln = hi - lo
    hidx = np.concatenate([np.arange(a, b) for a, b in zip(lo, hi)]) if ln.sum() else np.zeros(0, np.int64)
    he = np.repeat(np.arange(nE), ln); hit = h_item[hidx]; hts = h_ts[hidx]
    keep = hts < cut
    he, hit, hts = he[keep], hit[keep], hts[keep]; ln = np.bincount(he, minlength=nE)
    last = np.full(nE, -1, np.int64); lts = np.zeros(nE)
    if len(hit):
        o = np.lexsort((hts, he)); ends = np.cumsum(ln) - 1; okE = ln > 0
        last[okE] = hit[o][ends[okE]]; lts[okE] = hts[o][ends[okE]]
    return he, hit, ln, last, lts            # he is sorted by event (np.repeat order survives the filter)


def hist_cos(qn, it, er, nE, H):
    he, hit, ln, last, _ = H
    hs = np.zeros((nE, qn.shape[1]), np.float32); np.add.at(hs, he, qn[hit])
    hm = hs / np.maximum(ln, 1)[:, None]
    hmn = hm / (np.linalg.norm(hm, axis=1, keepdims=True) + 1e-6)
    c = {"hmean_cos": (hmn[er] * qn[it]).sum(1)}
    lq = np.where((last >= 0)[:, None], qn[np.maximum(last, 0)], 0)
    c["last_cos"] = (lq[er] * qn[it]).sum(1)
    mx = np.full(len(it), -2.0, np.float32)
    for j in range(10):
        rr = np.repeat(np.arange(nE) * 10 + j, ln)          # row of slot j for each history entry (lines up with hit)
        np.maximum.at(mx, rr, (qn[it[rr]] * qn[hit]).sum(1))
    c["hmax_cos"] = np.where(ln[er] > 0, mx, 0)
    return c


# ---------------------------------------------------------------- one bag member: fit + its per-row columns (worker)
def fit_cols(task):
    cut, seed, k, ws, evs = task
    t1 = time.time()
    P, Q, G, npos, nskp = fit(cut, seed, k, ws)
    pnz = np.linalg.norm(P, axis=1); qnz = np.linalg.norm(Q, axis=1)
    assert (pnz > 0).sum() > 100 and (qnz > 0).sum() > 100, "degenerate fit"
    rP = float(np.sqrt((pnz[pnz > 0] ** 2).mean())); rQ = float(np.sqrt((qnz[qnz > 0] ** 2).mean()))
    pn = P / (pnz[:, None] + 1e-6); qn = Q / (qnz[:, None] + 1e-6)
    out = {n: [] for n in PER_FIT}
    for s in range(0, len(evs), CH):
        E_ = evs[s:s + CH]; nE = len(E_); u = e_user[E_]
        rows = ev_rows[E_].ravel(); it = r_item[rows]; er = np.repeat(np.arange(nE), 10)
        q = Q[it]
        out["dotf"].append((P[u][er] * q).sum(1) / (rP * rQ))
        out["cosf"].append((pn[u][er] * qn[it]).sum(1))
        Gi = np.linalg.inv(G[u])
        q3 = q.reshape(nE, 10, k)
        out["pvar"].append(np.einsum("ejk,ekl,ejl->ej", q3, Gi, q3).ravel() * LAM / rQ ** 2)
        out["pnorm"].append(pnz[u][er] / rP); out["qnorm"].append(qnz[it] / rQ)
        for n, v in hist_cos(qn, it, er, nE, own_hist(E_, cut)).items():
            out[n].append(v)
    out = {n: np.concatenate(v).astype(np.float32) for n, v in out.items()}
    for n, v in out.items():
        assert v.shape == (10 * len(evs),) and np.isfinite(v).all(), (n, cut, seed, k)
    print(f"  fit cut {cut} seed {seed} K {k} WS {ws}: obs pos {npos} skip {nskp}, rP {rP:.3f} rQ {rQ:.3f}, "
          f"{len(evs)} events scored, {time.time() - t1:.0f}s [{time.time()-t0:.0f}s]", flush=True)
    return (cut, seed, k), out


def run_fits(evs_by_cut):
    tasks = [(c, s, k, ws_of(k), evs_by_cut[c]) for k in sorted(KS, reverse=True) for c in evs_by_cut for s in SEEDS]
    log(f"{len(tasks)} fits ({len(evs_by_cut)} cutoffs x {len(FITS)} bag members), NJOBS {NJOBS}")
    res = {}
    if NJOBS <= 1:
        for t in tasks:
            key, v = fit_cols(t); res[key] = v
    else:   # fork: workers inherit the module arrays copy-on-write; one task per child process (returns memory)
        with mp.get_context("fork").Pool(NJOBS, maxtasksperchild=1) as pool:
            for key, v in pool.imap_unordered(fit_cols, tasks, chunksize=1):
                res[key] = v
    assert len(res) == len(tasks)
    return res


# ---------------------------------------------------------------- frame assembly (main process)
def counts(cut):
    pre_row = (e_ts < cut)[r_ev]
    cu, ci, cc = r_user[pre_row], r_item[pre_row], r_click[pre_row]
    hk = h_ts < cut
    pos = np.unique(np.concatenate([hu[hk].astype(np.int64) * NI + h_item[hk], cu[cc == 1].astype(np.int64) * NI + ci[cc == 1]]))
    skp = np.unique(cu[cc == 0].astype(np.int64) * NI + ci[cc == 0]); skp = skp[~np.isin(skp, pos)]
    return dict(u_clk=np.bincount(pos // NI, minlength=NU), u_skip=np.bincount(skp // NI, minlength=NU),
                i_clk=np.bincount(pos % NI, minlength=NI), i_skip=np.bincount(skp % NI, minlength=NI),
                i_rclk=np.bincount(ci[cc == 1], minlength=NI), i_rimp=np.bincount(ci, minlength=NI),
                i_hist=np.bincount(h_item[hk], minlength=NI))


def ctx_cols(cut, evs):
    """fit-free columns: own history length / last-click age / repeat count (h_ts < cut), pre-cutoff counts, time."""
    cn = counts(cut); out = []
    for s in range(0, len(evs), CH):
        E_ = evs[s:s + CH]; nE = len(E_); u = e_user[E_]
        rows = ev_rows[E_].ravel(); it = r_item[rows]; er = np.repeat(np.arange(nE), 10)
        he, hit, ln, last, lts = own_hist(E_, cut)
        c = {"hlen": ln[er].astype(np.float32), "dt_last": np.where(ln > 0, (e_ts[E_] - lts) / 3600.0, -1)[er]}
        same = np.zeros(len(rows), np.float32)
        for j in range(10):
            rr = np.repeat(np.arange(nE) * 10 + j, ln)
            np.add.at(same, rr, (it[rr] == hit).astype(np.float32))
        c["h_same"] = same
        c["u_clk"] = cn["u_clk"][u][er]; c["u_skip"] = cn["u_skip"][u][er]
        c["i_clk"] = cn["i_clk"][it]; c["i_skip"] = cn["i_skip"][it]; c["i_hist"] = cn["i_hist"][it]
        c["i_rimp"] = cn["i_rimp"][it]; c["i_ctr"] = (cn["i_rclk"][it] + 0.5) / (cn["i_rimp"][it] + 8)
        c["e_tb"] = e_tb[E_][er]; c["e_dt"] = e_dt[E_][er]
        out.append(c)
    return {n: np.concatenate([o[n] for o in out]) for n in out[0]}


def add_rel(c, nE, names, sm=()):
    for nm in names:
        M = c[nm].reshape(nE, 10).astype(np.float64)
        c[nm + "_dmax"] = (M - M.max(1, keepdims=True)).ravel()
        c[nm + "_dmean"] = (M - M.mean(1, keepdims=True)).ravel()
        c[nm + "_rk"] = (rankdata(M, axis=1) / 10).ravel()
        if nm in sm:
            lse = logsumexp(M, axis=1, keepdims=True)
            c[nm + "_sm"] = (M - lse).ravel(); c[nm + "_lse"] = np.repeat(lse.ravel(), 10)


def frame(cut, evs, res):
    rows = ev_rows[evs].ravel(); nE = len(evs)
    per = [res.pop((cut, s, k)) for (s, k) in FITS]
    c = {}
    for n in PER_FIT:
        M = np.stack([p[n] for p in per]); assert M.shape == (len(FITS), len(rows))
        c[n + "_m"] = M.mean(0); c[n + "_sd"] = M.std(0)
    for (s, k), p in zip(FITS, per):
        c[f"cosf_k{k}s{s}"] = p["cosf"]
    del per
    c.update(ctx_cols(cut, evs))
    add_rel(c, nE, ["dotf_m", "cosf_m", "pvar_m", "hmean_cos_m", "hmax_cos_m", "last_cos_m", "qnorm_m", "i_ctr"],
            sm=("dotf_m", "cosf_m"))
    names = list(c)
    X = np.column_stack([c[n].astype(np.float32) for n in names]); del c
    assert X.shape == (len(rows), len(names)) and len(set(names)) == len(names)
    bad = [n for j, n in enumerate(names) if not np.isfinite(X[:, j]).all()]
    assert not bad, f"non-finite columns {bad}"
    log(f"frame cut {cut}: {nE} events, {X.shape[1]} cols")
    return X, names, rows


# ---------------------------------------------------------------- heads
def lgb_head(Xtr, ytr, names, Xsc, yown=None):
    import lightgbm as lgb
    prm = dict(objective="binary", learning_rate=LR, num_leaves=LEAVES, min_data_in_leaf=MINDATA, feature_fraction=0.8,
               bagging_fraction=0.8, bagging_freq=1, lambda_l2=1.0, verbose=-1, num_threads=NT)
    ds = lgb.Dataset(Xtr, ytr, feature_name=names, free_raw_data=False)
    preds = []
    for sd in range(NSEED):
        prm["seed"] = sd
        bst = lgb.train(prm, ds, NR)
        p = bst.predict(Xsc); preds.append(rk(p))
        log(f"LightGBM seed {sd} done" + (f": AUC (own rows) {roc_auc_score(yown, p):.5f}" if yown is not None else ""))
    imp = sorted(zip(bst.feature_importance("gain"), names), reverse=True)[:20]
    log("top gain: " + ", ".join(f"{n} {g:.0f}" for g, n in imp))
    return np.mean(preds, 0)


def mnl_head(Xtr, ytr, Xsc):
    """11-way slate MNL: rows grouped by event (10 consecutive rows = one slate, ev_rows order)."""
    import torch
    import torch.nn as nn
    import torch.nn.functional as TF
    torch.set_num_threads(NT)
    nf = Xtr.shape[1]
    assert Xtr.shape[0] % 10 == 0 and Xsc.shape[0] % 10 == 0 and Xsc.shape[1] == nf
    slog = lambda X: (np.sign(X) * np.log1p(np.abs(X))).astype(np.float32)
    Ztr = slog(Xtr); mu = Ztr.mean(0); sd = Ztr.std(0) + 1e-6           # training-frame statistics only
    Ttr = torch.from_numpy(np.clip((Ztr - mu) / sd, -5, 5).astype(np.float32)).view(-1, 10, nf); del Ztr
    Tsc = torch.from_numpy(np.clip((slog(Xsc) - mu) / sd, -5, 5).astype(np.float32)).view(-1, 10, nf)
    Y = ytr.reshape(-1, 10).astype(np.int64)
    assert (Y.sum(1) <= 1).all(), "slate with more than one click"
    tgt = torch.from_numpy(np.where(Y.sum(1) > 0, Y.argmax(1), 10).astype(np.int64))
    nEv = len(tgt); assert Ttr.shape[0] == nEv

    def logits(f, g, x):
        return torch.cat([f(x).squeeze(-1), g(torch.cat([x.mean(1), x.max(1).values], 1))], 1)

    outs = []
    for seed in range(MNL_SEEDS):
        torch.manual_seed(seed)
        f = nn.Sequential(nn.Linear(nf, MNL_H), nn.ReLU(), nn.Linear(MNL_H, MNL_H), nn.ReLU(), nn.Linear(MNL_H, 1))
        g = nn.Sequential(nn.Linear(2 * nf, MNL_H), nn.ReLU(), nn.Linear(MNL_H, 1))
        opt = torch.optim.Adam(list(f.parameters()) + list(g.parameters()), lr=MNL_LR)
        for ep in range(MNL_EP):
            perm = torch.randperm(nEv); tot = 0.0
            for b in range(0, nEv, MNL_BS):
                j = perm[b:b + MNL_BS]
                loss = TF.cross_entropy(logits(f, g, Ttr[j]), tgt[j])
                opt.zero_grad(); loss.backward(); opt.step(); tot += float(loss.detach()) * len(j)
            log(f"MNL seed {seed} epoch {ep} train CE {tot / nEv:.4f}")
        with torch.no_grad():
            lp = torch.cat([torch.log_softmax(logits(f, g, Tsc[a:a + 65536]), 1)[:, :10]
                            for a in range(0, Tsc.shape[0], 65536)]).reshape(-1).numpy().astype(np.float64)
        assert lp.shape == (Xsc.shape[0],) and np.isfinite(lp).all()
        outs.append(rk(lp))
    return np.mean(outs, 0)


def pick(evs, seed):
    """SMOKE: a sorted random subset of SMOKE_N events (whole slates)."""
    if not SMOKE or len(evs) <= SMOKE_N:
        return evs
    return np.sort(np.random.default_rng(seed).choice(evs, SMOKE_N, replace=False))


# ---------------------------------------------------------------- run
if MODE == "head":
    evs_by_cut = {}
    for d in TRDAYS:
        assert 1 <= d <= 3, "head mode trains on frames strictly before the VAL_DAY=4 cutoff"
        cd = C4 - (4 - d) * DAY
        evs_by_cut[cd] = pick(np.where((e_ts >= cd) & (e_ts < cd + DAY))[0], d); assert len(evs_by_cut[cd])
    pev_s = pick(pev, 99)
    evs_by_cut[C4] = pev_s
    res = run_fits(evs_by_cut)
    Xs, ys = [], []
    for d in TRDAYS:
        cd = C4 - (4 - d) * DAY
        Xd, names, rows_tr = frame(cd, evs_by_cut[cd], res)
        Xs.append(Xd); ys.append(r_click[rows_tr].astype(np.int8))
    Xtr = np.vstack(Xs); ytr = np.concatenate(ys); del Xs
    log(f"train rows {len(ytr)} ctr {ytr.mean():.4f}, {len(names)} cols")
    Xva, nva, rows_va = frame(C4, pev_s, res)
    assert nva == names and not res, "train / val column mismatch or unused fits"
    yva = r_click[rows_va]
    bagcos = to_pool(rows_va, Xva[:, names.index("cosf_m")].astype(np.float64))
    report("raw bag cosf_m", bagcos)
    report("raw bag dotf_m", to_pool(rows_va, Xva[:, names.index("dotf_m")].astype(np.float64)), bagcos)
    s0, k0 = FITS[0]
    report(f"raw single cosf_k{k0}s{s0}", to_pool(rows_va, Xva[:, names.index(f"cosf_k{k0}s{s0}")].astype(np.float64)), bagcos)
    for kk in KS:   # per-K bag means
        j = [names.index(f"cosf_k{kk}s{s}") for s in SEEDS]
        report(f"raw K{kk} bag cos", to_pool(rows_va, Xva[:, j].astype(np.float64).mean(1)), bagcos)
    sv = to_pool(rows_va, lgb_head(Xtr, ytr, names, Xva, yva))
    report(f"L6 LightGBM head {OUTN}", sv, bagcos)
    assert sv.shape == (479090,) and (SMOKE or np.isfinite(sv).all())
    np.save(f"{D}/{OUTN}_va.npy", sv); np.save(f"{D}/{OUTN}_rawcos_va.npy", bagcos); np.save(f"{D}/{OUTN}_Rva.npy", ri)
    log(f"saved {D}/{OUTN}_va.npy, {D}/{OUTN}_rawcos_va.npy, {D}/{OUTN}_Rva.npy (pool va_rowidx order)")
    if MNL:
        sm = to_pool(rows_va, mnl_head(Xtr, ytr, Xva))
        report(f"L6 MNL head {OUTN}mnl", sm, bagcos)
        log(f"within Spearman MNL vs LightGBM head {within_spearman(sm[np.isfinite(sm)], sv[np.isfinite(sv)]):.4f}")
        assert sm.shape == (479090,) and (SMOKE or np.isfinite(sm).all())
        np.save(f"{D}/{OUTN}mnl_va.npy", sm)
        log(f"saved {D}/{OUTN}mnl_va.npy (pool va_rowidx order)")

if MODE == "final":
    ev_all = np.arange(nEt, nE_all)
    evs_by_cut = {}
    for d in TRDAYS:
        assert 1 <= d <= 6, d
        cd = C4 + (d - 4) * DAY
        tr = pick(np.where((e_ts >= cd) & (e_ts < min(cd + DAY, C7)))[0], d)
        assert len(tr) and tr.max() < nEt                     # frames never contain eval events
        evs_by_cut[cd] = tr
    ev_s = pick(ev_all, 99)
    assert C7 not in evs_by_cut
    evs_by_cut[C7] = ev_s
    res = run_fits(evs_by_cut)
    Xs, ys = [], []
    for d in TRDAYS:
        cd = C4 + (d - 4) * DAY
        Xd, names, rows_tr = frame(cd, evs_by_cut[cd], res)
        Xs.append(Xd); ys.append(r_click[rows_tr].astype(np.int8)); del Xd
    Xtr = np.vstack(Xs); ytr = np.concatenate(ys); del Xs
    log(f"train rows {len(ytr)} ctr {ytr.mean():.4f}, {len(names)} cols")
    Xev, nev, rows_ev = frame(C7, ev_s, res)
    assert nev == names and not res and (rows_ev >= nRt).all()
    nRe = len(r_ev) - nRt
    outs = {"": lgb_head(Xtr, ytr, names, Xev), "_rawcos": Xev[:, names.index("cosf_m")].astype(np.float64)}
    if MNL:
        outs["mnl"] = mnl_head(Xtr, ytr, Xev)
    os.makedirs(f"{D}/l1", exist_ok=True)
    for suf, val in outs.items():
        pe = np.full(nRe, np.nan); pe[rows_ev - nRt] = val                    # eval.npz row order
        assert len(pe) == 529390 and (SMOKE or np.isfinite(pe).all()) and np.isfinite(pe[rows_ev - nRt]).all()
        np.save(f"{D}/l1/{OUTN}{suf}_ev.npy", pe)
        log(f"saved {D}/l1/{OUTN}{suf}_ev.npy (eval.npz row order), scored {np.isfinite(pe).sum()}, mean {np.nanmean(pe):.4f}")
    np.save(f"{D}/l1/mg_l6_Rev.npy", np.arange(nRe))
    log(f"saved {D}/l1/mg_l6_Rev.npy")
