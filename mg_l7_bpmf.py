"""loop-magpie L7: Gibbs BPMF on L1's signed observed-only matrix, started from L1's ALS solution, + own LightGBM head.
Self-written numpy/scipy from the standard BPMF equations (Salakhutdinov & Mnih 2008); the L1 parts (matrix, ALS init,
history/count/slate-relative columns, MODE=head|final plumbing) are copied from mg_l1_sals.py / mg_l6_bag.py (not imported).

  Data at cutoff c (identical to L1): observed cells only. Every distinct pre-cutoff click pair (train clicks with e_ts < c
  + history-log entries with h_ts < c): target +1, weight 1. Every distinct pre-cutoff skipped pair that was never a click:
  target -A, weight WS. Nothing on unobserved cells.
  Model: t_ui ~ N(p_u.q_i, 1 / (alpha * w_ui));  p_u ~ N(mu_P, Lam_P^-1),  q_i ~ N(mu_Q, Lam_Q^-1);
         (mu, Lam) ~ Normal-Wishart(mu0 = 0, beta0 = B0, W0 = I, nu0 = K) per side;  alpha = 1 / SIG2 fixed, or
         SIG2=sample: alpha ~ Gamma(GA0 + n/2, GB0 + sum w r^2 / 2) (shape, rate).
  Hyperparameters are sampled from the users / items that have >= 1 observed cell at c; users / items with none are drawn
  from the prior (their exact conditional), so eval-only users / unseen items get prior predictive draws.
  Gibbs sweep: (mu_Q, Lam_Q) | Q;  (mu_P, Lam_P) | P;  [alpha | P, Q];  P | Q;  Q | P.  Conditional of p_u:
    G_u = Lam_P + alpha sum_i w_ui q_i q_i',  b_u = Lam_P mu_P + alpha sum_i w_ui t_ui q_i,  p_u = G_u^-1 b_u + L_u^-T z
  (G_u = L_u L_u', z ~ N(0, I)), batched over blocks of CHB users (sparse W @ vec(q q') as L1); items likewise.
  Init: L1's ridge ALS (INIT=svd: truncated SVD of the signed matrix, ALS_SW sweeps, ridge LAM). SWEEPS sweeps, the first
  BURN discarded, then every THIN-th sample accumulated on the scored rows of that cutoff (known in advance):
    pm_dot = E[p.q], psd = sd[p.q], pm_cos = E[cos(p, q)], pwin = P(p.q > max of the other 9 slate items),
    prk = E[within-slate rank of p.q] / 10;  plus P-bar, Q-bar, per-user / per-item posterior variance traces.
  Head columns: the posterior row columns (+ pz = pm_dot / psd, pucb = pm_dot + psd), P-bar.Q-bar dot / cos / norms,
  variance traces, own-history cos (mean / max / last click) from Q-bar, L1's fit-free counts / time context, and
  slate-relative versions (dmax / dmean / rk, sm / lse for pm_dot and pm_cos). LightGBM NSEED x NR.

  MODE=head : chains at the cutoffs of TRDAYS (frames: events in [c, c + 1 day), targets r_click) and at VAL_DAY=4 (pool
              rows), run in parallel (fork pool, NJOBS). Writes data/<OUTN>_va.npy (head), data/<OUTN>_rawpm_va.npy (raw
              posterior mean E[p.q]), data/<OUTN>_rawwin_va.npy (raw pwin), all in pool va_rowidx order, and
              data/<OUTN>_Rva.npy (= va_rowidx).
  MODE=final: eval events appended to the train arrays (as mg_l1_sals.py MODE=final); frames TRDAYS (default 1..6),
              scoring cutoff 27 Jan. Writes data/l1/<OUTN>_ev.npy, data/l1/<OUTN>_rawpm_ev.npy (eval.npz row order) and
              data/l1/mg_l7_Rev.npy (= arange(529390)).
  SMOKE=1   : K 8, 2 ALS sweeps, 6 Gibbs sweeps (burn 2, thin 2), SMOKE_N events per frame / scored set (whole slates;
              chains use all data), one train day, NR 20, 1 LightGBM seed, no cache. Outputs get the suffix _smoke and
              hold NaN outside the subset (not gateable). Minutes.
  env: DATA_DIR, POOL, MODE, SMOKE, SMOKE_N, K, A, WS, LAM, INIT (svd|rand), ALS_SW, SWEEPS, BURN, THIN, SEED, SIG2
       (number or 'sample'), B0, GA0, GB0, CHB, LOGE, TRDAYS, NR, NSEED, LR, LEAVES, MINDATA, NT, NJOBS, FIT_NT, CACHE, OUTN
Leak: the chain at cutoff c reads only impressions/labels of slates with e_ts < c and history entries with h_ts < c
(asserted; eval events never). Scored events have e_ts >= c (asserted): their rows are only scored, never fitted. A scored
row adds only its own 10-item slate and its own history entries with h_ts < c. Head training rows at cutoff c' use the
c' chain. Hyperparameters are learnt from pre-cutoff cells only. Eval dummy labels never enter a chain or a frame.
"""
import os
E = os.environ.get
SMOKE = int(E("SMOKE", 0))
FIT_NT = int(E("FIT_NT", 2))
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):   # BLAS threads per chain process (before numpy)
    os.environ.setdefault(_v, str(FIT_NT))
import time
import multiprocessing as mp
import numpy as np
import scipy.sparse as sp
from scipy.special import logsumexp
from scipy.stats import rankdata, wishart
from sklearn.metrics import roc_auc_score

D = E("DATA_DIR", "data"); C4 = 1737676800; C7 = C4 + 3 * 86400; DAY = 86400
MODE = E("MODE", "head"); assert MODE in ("head", "final", "lib"), MODE   # lib: mg_head.py adapter import, runs nothing
SMOKE_N = int(E("SMOKE_N", 2000))
K = int(E("K", 8 if SMOKE else 16)); A = float(E("A", 0.3)); WS = float(E("WS", 0.1)); LAM = float(E("LAM", 3.0))
INIT = E("INIT", "svd"); assert INIT in ("svd", "rand"), INIT
ALS_SW = int(E("ALS_SW", 2 if SMOKE else 20))
SWEEPS = int(E("SWEEPS", 6 if SMOKE else 400)); BURN = int(E("BURN", 2 if SMOKE else 100)); THIN = int(E("THIN", 2))
SEED = int(E("SEED", 0))
SIG2 = E("SIG2", "0.25"); SAMPLE_ALPHA = SIG2 == "sample"
ALPHA0 = 4.0 if SAMPLE_ALPHA else 1.0 / float(SIG2)
B0 = float(E("B0", 2.0)); GA0 = float(E("GA0", 1.0)); GB0 = float(E("GB0", 1.0))
# PRIOR=ridge (default since the K16 box run): mu = 0, Lam = alpha * LAM * I fixed, i.e. the chain samples the posterior whose
# mode is exactly L1's ridge-ALS solution. PRIOR=nw = the original learnt Normal-Wishart hyperprior. Under nw the box run
# collapsed: Lam is estimated from a factor population dominated by ridge-shrunk near-zero cold rows, so the effective ridge
# Lam / alpha lands far above L1's collapse threshold (L1 LAM=10 -> raw dot AUC 0.539 / within 0.536, LAM=30 -> 0.531;
# logs_magpie/l1_*_K16_W0.1_L10|L30.log), and shrinkage feeds back (smaller factors -> larger Lam): pm_dot 0.53238 / 0.5366.
PRIOR = E("PRIOR", "ridge"); assert PRIOR in ("ridge", "nw"), PRIOR
QCHK = int(E("QCHK", 0 if SMOKE else 1))      # end-of-chain collapse guard on labelled non-val cutoffs (within-AUC floor)
CHB = int(E("CHB", 10000)); LOGE = int(E("LOGE", 1 if SMOKE else 25))
assert 0 <= BURN < SWEEPS and THIN >= 1 and ALPHA0 > 0 and K >= 2
NS_EXP = len(range(BURN, SWEEPS, THIN)); assert NS_EXP >= 1
NT = int(E("NT", 16))
NR = int(E("NR", 20 if SMOKE else (800 if MODE == "head" else 880))); NSEED = int(E("NSEED", 1 if SMOKE else 3))
LR = float(E("LR", 0.05)); LEAVES = int(E("LEAVES", 63)); MINDATA = int(E("MINDATA", 20 if SMOKE else 200))
_trd = ("3" if MODE == "head" else "6") if SMOKE else ("1,2,3" if MODE == "head" else "1,2,3,4,5,6")
TRDAYS = [int(x) for x in E("TRDAYS", _trd).split(",")]
NJOBS = int(E("NJOBS", len(TRDAYS) + 1))
_CACHE_ENV = str(E("CACHE", 0 if SMOKE else 1)); CACHE = int(_CACHE_ENV) if _CACHE_ENV.isdigit() else (0 if SMOKE else 1)   # drivers may pass CACHE=<dir> (mg_l9): treat as default
OUTN = E("OUTN", "mg_l7") + ("_smoke" if SMOKE else "")
TAG = (f"K{K}_A{A}_WS{WS}_L{LAM}_{INIT}{ALS_SW}_s2{SIG2}_b{B0}_pr{PRIOR}_sw{SWEEPS}b{BURN}t{THIN}_sd{SEED}_{MODE}"
       + ("_smoke" if SMOKE else ""))
CH = 20000                                     # events per feature chunk
ROWC = ["pm_dot", "psd", "pm_cos", "pwin", "prk"]
t0 = time.time()


def log(*a):
    print(*a, f"[{time.time()-t0:.0f}s]", flush=True)


log(f"L7 MODE {MODE} SMOKE {SMOKE} K {K} A {A} WS {WS} LAM {LAM} INIT {INIT} ALS_SW {ALS_SW} | SWEEPS {SWEEPS} BURN {BURN} "
    f"THIN {THIN} ({NS_EXP} samples) SIG2 {SIG2} B0 {B0} PRIOR {PRIOR} QCHK {QCHK} SEED {SEED} | TRDAYS {TRDAYS} NR {NR} NSEED {NSEED} LR {LR} | "
    f"NJOBS {NJOBS} FIT_NT {FIT_NT} NT {NT} CACHE {CACHE} OUTN {OUTN}")

# ---------------------------------------------------------------- data (as mg_l6_bag.py)
z = np.load(f"{D}/train.npz")
r_ev, r_user, r_item, r_click = z["r_ev"], z["r_user"], z["r_item"], z["r_click"]
e_user, e_ts, e_tb, e_dt, h_off, h_item, h_ts = z["e_user"], z["e_ts"], z["e_tb"], z["e_dt"], z["h_off"], z["h_item"], z["h_ts"]
NU, NI = 54456, 50000
nEt, nRt = len(e_user), len(r_ev)
if MODE == "final":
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

if MODE == "head":
    PZ = np.load(E("POOL", "C:/Users/luka/magpie_pool/pool_r6_rg.npz"))
    y = PZ["y_va"].astype(np.int8); ri = PZ["va_rowidx"].astype(np.int64)
    W0B = {'tsfx24g': 1, 'mnlx_lsf_k24_seed0': 4, 'mnlx_tsf_k16_seed0': 5, 'mnlx_tsf_k20_seed0': 3, 'mnlx_warm_k12_seed0': 2,
           'tsfxw14g': 1, 'tsfx20g': 2, 'tsfx16g': 8, 'lsfx24g': 6, 'rglgb': 16}
    blend = rk(sum(W0B[n] * rk(PZ[f"va_{n}"]) for n in W0B)); rg = PZ["va_rglgb"]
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
    if not has.any():
        return float("nan")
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
        txt += f" vs raw pm_dot {within_spearman(ss, ref[m]):.4f}"
    log(txt + (f" (rows {m.sum()})" if not m.all() else ""))


def to_pool(Xrows, vals):
    pos = np.full(len(r_ev), -1, np.int64); pos[Xrows] = np.arange(len(Xrows))
    j = pos[ri]; out = np.full(len(ri), np.nan); ok = j >= 0
    out[ok] = vals[j[ok]]
    if not SMOKE:
        assert ok.all()
    return out


# ---------------------------------------------------------------- the signed observed-only matrix (mg_l1_sals.py fit())
def build(cut):
    pre_row = (e_ts < cut)[r_ev]
    assert not pre_row[nRt:].any(), "eval rows inside a fit"
    cu, ci, cc = r_user[pre_row], r_item[pre_row], r_click[pre_row]
    hk = h_ts < cut
    pos = np.unique(np.concatenate([hu[hk].astype(np.int64) * NI + h_item[hk], cu[cc == 1].astype(np.int64) * NI + ci[cc == 1]]))
    skp = np.unique(cu[cc == 0].astype(np.int64) * NI + ci[cc == 0]); skp = skp[~np.isin(skp, pos)]
    U = np.concatenate([pos // NI, skp // NI]).astype(np.int32); I = np.concatenate([pos % NI, skp % NI]).astype(np.int32)
    T = np.concatenate([np.ones(len(pos)), -A * np.ones(len(skp))])
    Wt = np.concatenate([np.ones(len(pos)), WS * np.ones(len(skp))])
    Wu = sp.csr_matrix((Wt, (U, I)), shape=(NU, NI)); WTu = sp.csr_matrix((Wt * T, (U, I)), shape=(NU, NI))
    Wi = Wu.T.tocsr(); WTi = WTu.T.tocsr()
    assert Wu.nnz == len(U) == len(pos) + len(skp), "duplicate cells"     # each (u, i) at most once
    return dict(U=U, I=I, T=T, Wt=Wt, Wu=Wu, WTu=WTu, Wi=Wi, WTi=WTi, npos=len(pos), nskp=len(skp))


def outer_flat(F):
    k = F.shape[1]
    return (F[:, :, None] * F[:, None, :]).reshape(len(F), k * k)


def ridge_solve(Wm, WTm, F, n):
    k = F.shape[1]; Z = outer_flat(F)
    G = np.asarray(Wm @ Z).reshape(n, k, k); b = np.asarray(WTm @ F)
    G[:, np.arange(k), np.arange(k)] += LAM
    return np.linalg.solve(G, b[:, :, None])[:, :, 0]


def als_init(M, rng):
    """L1's ridge ALS (BIAS=0): the chain's starting point."""
    Q = rng.normal(0, 0.1, (NI, K))
    if INIT == "svd":
        from scipy.sparse.linalg import svds
        _, sv, vt = svds(M["WTu"].astype(np.float64), k=K, random_state=SEED)
        Q = vt.T * np.sqrt(sv)[None, :] + rng.normal(0, 1e-3, (NI, K))
    for s in range(ALS_SW):
        P = ridge_solve(M["Wu"], M["WTu"], Q, NU)
        Q = ridge_solve(M["Wi"], M["WTi"], P, NI)
    P = ridge_solve(M["Wu"], M["WTu"], Q, NU)
    assert np.isfinite(P).all() and np.isfinite(Q).all()
    return P, Q


# ---------------------------------------------------------------- Gibbs steps
def nw_sample(F, rng):
    """(mu, Lam) | rows F under Normal-Wishart(mu0 = 0, beta0 = B0, W0 = I, nu0 = K) (BPMF eq. 13-14)."""
    N, k = F.shape; assert N > k
    xbar = F.mean(0); S = np.cov(F, rowvar=False, bias=True)
    beta_s = B0 + N; nu_s = k + N; mu_s = N * xbar / (B0 + N)
    Winv = np.eye(k) + N * S + (B0 * N / (B0 + N)) * np.outer(xbar, xbar)
    W = np.linalg.inv(Winv); W = 0.5 * (W + W.T)
    Lam = np.asarray(wishart.rvs(df=nu_s, scale=W, random_state=rng)).reshape(k, k); Lam = 0.5 * (Lam + Lam.T)
    Lc = np.linalg.cholesky(beta_s * Lam)
    mu = mu_s + np.linalg.solve(Lc.T, rng.standard_normal(k))       # cov (beta_s Lam)^-1
    assert np.isfinite(Lam).all() and np.isfinite(mu).all()
    return mu, Lam


def cond_draw(Wm, WTm, F, n, Lam, mu, alpha, rng):
    """one draw of every row factor given the other side F: N(G^-1 b, G^-1), batched over CHB rows."""
    k = F.shape[1]; Z = outer_flat(F); lm = Lam @ mu
    out = np.empty((n, k))
    for a in range(0, n, CHB):
        bl = slice(a, min(a + CHB, n)); m = bl.stop - a
        G = alpha * np.asarray(Wm[bl] @ Z).reshape(m, k, k) + Lam[None]
        G = 0.5 * (G + np.swapaxes(G, 1, 2))
        b = alpha * np.asarray(WTm[bl] @ F) + lm[None]
        L = np.linalg.cholesky(G)                                     # G = L L'
        mean = np.linalg.solve(G, b[:, :, None])[:, :, 0]
        noise = np.linalg.solve(np.swapaxes(L, 1, 2), rng.standard_normal((m, k, 1)))[:, :, 0]   # L^-T z
        out[bl] = mean + noise
    return out


def resid_ss(M, P, Q):
    """sum w (t - p.q)^2 over observed cells, chunked."""
    U, I, T, Wt = M["U"], M["I"], M["T"], M["Wt"]; tot = 0.0
    for a in range(0, len(U), 2_000_000):
        sl = slice(a, a + 2_000_000)
        r = T[sl] - np.einsum("nk,nk->n", P[U[sl]], Q[I[sl]])
        tot += float((Wt[sl] * r * r).sum())
    return tot


def slate_stats(P, Q, ur, ir):
    s = np.einsum("nk,nk->n", P[ur], Q[ir])
    pnr = np.linalg.norm(P, axis=1) + 1e-9; qnr = np.linalg.norm(Q, axis=1) + 1e-9
    cos = s / (pnr[ur] * qnr[ir])
    S2 = s.reshape(-1, 10); srt = np.sort(S2, axis=1); top1 = srt[:, -1:]; top2 = srt[:, -2:-1]
    oth = np.where(S2 >= top1, top2, top1)                # max over the other 9 slate items
    win = (S2 > oth).ravel()
    prk = (rankdata(S2, axis=1) / 10).ravel()
    return s, cos, win, prk


# ---------------------------------------------------------------- one chain (worker)
def chain(task):
    cut, evs = task
    path = f"{D}/mg_l7_cache/c{cut}_{TAG}_n{len(evs)}.npz"
    if CACHE and os.path.exists(path):
        R = dict(np.load(path)); assert len(R["pm_dot"]) == 10 * len(evs)
        # the cache must be this cutoff's chain on exactly these scored events in this order (row accumulators are
        # stored in ev_rows[evs].ravel() order; a same-length file for a different order would silently misalign)
        assert "cut" in R and int(R["cut"]) == cut and np.array_equal(R["evs"], np.asarray(evs)), f"stale cache {path}"
        print(f"  chain cut {cut}: loaded {path}", flush=True)
        return cut, R
    t1 = time.time()
    assert e_ts[evs].min() >= cut, "scored event before its cutoff"
    rng = np.random.default_rng([SEED, cut])
    M = build(cut)
    P, Q = als_init(M, rng)
    rows = ev_rows[evs].ravel(); ur = np.repeat(e_user[evs], 10); ir = r_item[rows]
    assert np.array_equal(ur, r_user[rows]) and np.array_equal(r_ev[rows], np.repeat(np.asarray(evs), 10)), "scored rows misaligned"
    yr = r_click[rows].astype(np.int8) if cut < C7 else np.zeros(len(rows), np.int8)   # logging only, never fitted
    actU = np.diff(M["Wu"].indptr) > 0; actI = np.diff(M["Wi"].indptr) > 0
    nobs = len(M["U"]); sw_tot = float(M["Wt"].sum())
    s0, _, _, _ = slate_stats(P, Q, ur, ir); auc0 = within_auc(s0, yr)
    print(f"  chain cut {cut}: obs {nobs} (pos {M['npos']}, skip {M['nskp']}), active users {actU.sum()} items {actI.sum()}, "
          f"ALS init wRMSE {np.sqrt(resid_ss(M, P, Q) / sw_tot):.4f} within-AUC {auc0:.4f}, "
          f"{len(evs)} events scored [{time.time()-t0:.0f}s]", flush=True)
    acc = {n: np.zeros(len(rows)) for n in ["s", "s2", "cos", "win", "prk"]}
    Ps = np.zeros((NU, K)); Qs = np.zeros((NI, K)); Pss = np.zeros(NU); Qss = np.zeros(NI)
    ns = 0; alpha = ALPHA0; asum = 0.0
    for sw in range(SWEEPS):
        if SAMPLE_ALPHA:
            alpha = rng.gamma(GA0 + 0.5 * nobs, 1.0 / (GB0 + 0.5 * resid_ss(M, P, Q)))
        if PRIOR == "nw":
            muQ, LamQ = nw_sample(Q[actI], rng)
            muP, LamP = nw_sample(P[actU], rng)
        else:   # fixed ridge prior: G_u = alpha (LAM I + sum w q q'), the posterior mode is L1's ALS solution
            muP = muQ = np.zeros(K); LamP = LamQ = alpha * LAM * np.eye(K)
        P = cond_draw(M["Wu"], M["WTu"], Q, NU, LamP, muP, alpha, rng)
        Q = cond_draw(M["Wi"], M["WTi"], P, NI, LamQ, muQ, alpha, rng)
        assert np.isfinite(P).all() and np.isfinite(Q).all(), (cut, sw)
        if sw >= BURN and (sw - BURN) % THIN == 0:
            s, cos, win, prk = slate_stats(P, Q, ur, ir)
            acc["s"] += s; acc["s2"] += s * s; acc["cos"] += cos; acc["win"] += win; acc["prk"] += prk
            Ps += P; Qs += Q; Pss += (P * P).sum(1); Qss += (Q * Q).sum(1); ns += 1; asum += alpha
        if sw % LOGE == 0 or sw == SWEEPS - 1:
            s, _, _, _ = slate_stats(P, Q, ur, ir)
            txt = (f"  chain cut {cut} sweep {sw}: alpha {alpha:.3f} wRMSE {np.sqrt(resid_ss(M, P, Q) / sw_tot):.4f} "
                   f"eff. ridge P {np.trace(LamP) / K / alpha:.2f} Q {np.trace(LamQ) / K / alpha:.2f} (L1 LAM {LAM}; >=10 collapsed in L1) "
                   f"prior sd P {np.sqrt(np.trace(np.linalg.inv(LamP)) / K):.4f} Q {np.sqrt(np.trace(np.linalg.inv(LamQ)) / K):.4f} "
                   f"|mu_P| {np.linalg.norm(muP):.3f} |mu_Q| {np.linalg.norm(muQ):.3f} | sample within-AUC {within_auc(s, yr):.4f}")
            if ns:
                txt += f" running-mean within-AUC {within_auc(acc['s'] / ns, yr):.4f} ({ns} samples)"
            print(txt + f" [{time.time()-t0:.0f}s]", flush=True)
    assert ns == NS_EXP, (ns, NS_EXP)
    pm = acc["s"] / ns
    R = dict(pm_dot=pm, psd=np.sqrt(np.maximum(acc["s2"] / ns - pm * pm, 0)), pm_cos=acc["cos"] / ns,
             pwin=acc["win"] / ns, prk=acc["prk"] / ns)
    R = {n: v.astype(np.float32) for n, v in R.items()}
    Pb = Ps / ns; Qb = Qs / ns
    R.update(Pbar=Pb.astype(np.float32), Qbar=Qb.astype(np.float32),
             pvtr=np.maximum(Pss / ns - (Pb * Pb).sum(1), 0).astype(np.float32),
             qvtr=np.maximum(Qss / ns - (Qb * Qb).sum(1), 0).astype(np.float32), alpha_mean=np.float64(asum / ns),
             cut=np.int64(cut), evs=np.asarray(evs, np.int64))
    for n in ROWC:
        assert R[n].shape == (len(rows),) and np.isfinite(R[n]).all(), (n, cut)
    aucpm = within_auc(pm, yr)
    print(f"  chain cut {cut} done: {ns} samples, mean alpha {asum / ns:.3f}, posterior-mean within-AUC "
          f"{aucpm:.4f} (ALS init {auc0:.4f}), mean psd {R['psd'].mean():.4f}, {time.time() - t1:.0f}s [{time.time()-t0:.0f}s]", flush=True)
    # collapse guard, only on labelled cutoffs whose scored rows are head TRAINING rows (never the val pool / eval rows)
    if QCHK and MODE in ("head", "final") and cut < C7 and not (MODE == "head" and cut >= C4):   # not under mg_l9 (lib, LEAKTEST)
        assert aucpm > 0.6 and aucpm > auc0 - 0.05, (f"chain cut {cut} collapsed: posterior-mean within-AUC {aucpm:.4f} vs "
                                                      f"ALS init {auc0:.4f} (PRIOR {PRIOR}; QCHK=0 to override)")
    if CACHE:
        os.makedirs(f"{D}/mg_l7_cache", exist_ok=True); np.savez(path, **R)
    return cut, R


def run_chains(evs_by_cut):
    tasks = [(c, evs_by_cut[c]) for c in sorted(evs_by_cut, reverse=True)]
    log(f"{len(tasks)} chains, NJOBS {NJOBS}")
    res = {}
    if NJOBS <= 1:
        for t in tasks:
            c, R = chain(t); res[c] = R
    else:   # fork: workers inherit the module arrays copy-on-write; one chain per child process
        with mp.get_context("fork").Pool(min(NJOBS, len(tasks)), maxtasksperchild=1) as pool:
            for c, R in pool.imap_unordered(chain, tasks, chunksize=1):
                res[c] = R
    assert len(res) == len(tasks)
    for c, evs in tasks:    # each returned chain carries its own cutoff and scored-event list
        assert int(res[c]["cut"]) == c and np.array_equal(res[c]["evs"], np.asarray(evs)), f"chain result mismatch at {c}"
    return res


# ---------------------------------------------------------------- frame columns (copied from mg_l6_bag.py, HCUT=1)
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
    return he, hit, ln, last, lts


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
        rr = np.repeat(np.arange(nE) * 10 + j, ln)
        np.maximum.at(mx, rr, (qn[it[rr]] * qn[hit]).sum(1))
    c["hmax_cos"] = np.where(ln[er] > 0, mx, 0)
    return c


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


def ctx_cols(cut, evs, qn):
    """fit-free context (L1/L6) + own-history cos from the posterior-mean item vectors."""
    cn = counts(cut); out = []
    for s in range(0, len(evs), CH):
        E_ = evs[s:s + CH]; nE = len(E_); u = e_user[E_]
        rows = ev_rows[E_].ravel(); it = r_item[rows]; er = np.repeat(np.arange(nE), 10)
        H = own_hist(E_, cut); he, hit, ln, last, lts = H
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
        c.update(hist_cos(qn, it, er, nE, H))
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
    R = res.pop(cut)
    rows = ev_rows[evs].ravel(); nE = len(evs); u = e_user[evs]; er = np.repeat(np.arange(nE), 10); it = r_item[rows]
    c = {n: R[n].astype(np.float64) for n in ROWC}
    assert all(len(v) == len(rows) for v in c.values())
    c["pz"] = c["pm_dot"] / (c["psd"] + 1e-6); c["pucb"] = c["pm_dot"] + c["psd"]
    Pb, Qb = R["Pbar"].astype(np.float64), R["Qbar"].astype(np.float64)
    assert Pb.shape == (NU, K) and Qb.shape == (NI, K)
    pnr = np.linalg.norm(Pb, axis=1); qnr = np.linalg.norm(Qb, axis=1)
    c["dotbar"] = (Pb[u][er] * Qb[it]).sum(1); c["cosbar"] = c["dotbar"] / ((pnr[u][er] + 1e-6) * (qnr[it] + 1e-6))
    c["pnorm"] = pnr[u][er]; c["qnorm"] = qnr[it]; c["pvtr"] = R["pvtr"][u][er]; c["qvtr"] = R["qvtr"][it]
    qn = (Qb / (qnr[:, None] + 1e-6)).astype(np.float32)
    c.update(ctx_cols(cut, evs, qn))
    add_rel(c, nE, ["pm_dot", "pm_cos", "psd", "pucb", "pz", "dotbar", "hmean_cos", "hmax_cos", "last_cos", "i_ctr", "qnorm"],
            sm=("pm_dot", "pm_cos"))
    names = list(c)
    X = np.column_stack([np.asarray(c[n], dtype=np.float32) for n in names]); del c
    assert X.shape == (len(rows), len(names)) and len(set(names)) == len(names)
    bad = [n for j, n in enumerate(names) if not np.isfinite(X[:, j]).all()]
    assert not bad, f"non-finite columns {bad}"
    # alignment: X row k = row rows[k] of event evs[k // 10]; P-bar.Q-bar recomputed with independent (r_user, r_item) indexing
    assert int(R["cut"]) == cut and np.array_equal(R["evs"], np.asarray(evs)), "chain of another cutoff / event list"
    assert (r_ev[rows].reshape(nE, 10) == np.asarray(evs)[:, None]).all(), "frame rows not in ev_rows[evs] order"
    smp = np.random.default_rng(cut).choice(len(rows), min(len(rows), 1000), replace=False)
    dd = (Pb[r_user[rows[smp]]] * Qb[r_item[rows[smp]]]).sum(1)
    assert np.allclose(X[smp, names.index("dotbar")], dd, rtol=1e-3, atol=1e-5), "dotbar misaligned"
    log(f"frame cut {cut}: {nE} events, {X.shape[1]} cols, chain mean alpha {float(R['alpha_mean']):.3f}")
    return X, names, rows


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
    res = run_chains(evs_by_cut)
    Xs, ys = [], []
    for d in TRDAYS:
        cd = C4 - (4 - d) * DAY
        Xd, names, rows_tr = frame(cd, evs_by_cut[cd], res)
        Xs.append(Xd); ys.append(r_click[rows_tr].astype(np.int8)); del Xd
    Xtr = np.vstack(Xs); ytr = np.concatenate(ys); del Xs
    log(f"train rows {len(ytr)} ctr {ytr.mean():.4f}, {len(names)} cols")
    Pb4, Qb4 = res[C4]["Pbar"].astype(np.float64), res[C4]["Qbar"].astype(np.float64)   # kept past frame()'s pop
    Xva, nva, rows_va = frame(C4, pev_s, res)
    assert nva == names and not res, "train / val column mismatch or unused chains"
    yva = r_click[rows_va]
    rawpm = to_pool(rows_va, Xva[:, names.index("pm_dot")].astype(np.float64))
    # pool-order check: 1,000 pool rows, P-bar.Q-bar straight from the day-4 factors at (r_user[ri], r_item[ri])
    ps = np.where(np.isfinite(rawpm))[0]; ps = np.random.default_rng(4).choice(ps, min(len(ps), 1000), replace=False)
    dbp = to_pool(rows_va, Xva[:, names.index("dotbar")].astype(np.float64))[ps]
    assert np.allclose(dbp, (Pb4[r_user[ri[ps]]] * Qb4[r_item[ri[ps]]]).sum(1), rtol=1e-3, atol=1e-5), "pool dotbar misaligned"
    del Pb4, Qb4
    report("raw pm_dot (posterior mean)", rawpm)
    for n in ["pm_cos", "pwin", "prk", "pucb", "dotbar", "cosbar", "psd"]:
        report(f"raw {n}", to_pool(rows_va, Xva[:, names.index(n)].astype(np.float64)), rawpm)
    rawwin = to_pool(rows_va, Xva[:, names.index("pwin")].astype(np.float64))
    sv = to_pool(rows_va, lgb_head(Xtr, ytr, names, Xva, yva))
    report(f"L7 LightGBM head {OUTN}", sv, rawpm)
    assert sv.shape == (479090,) and (SMOKE or np.isfinite(sv).all())
    np.save(f"{D}/{OUTN}_va.npy", sv); np.save(f"{D}/{OUTN}_rawpm_va.npy", rawpm); np.save(f"{D}/{OUTN}_rawwin_va.npy", rawwin)
    np.save(f"{D}/{OUTN}_Rva.npy", ri)
    log(f"saved {D}/{OUTN}_va.npy, {D}/{OUTN}_rawpm_va.npy, {D}/{OUTN}_rawwin_va.npy, {D}/{OUTN}_Rva.npy (pool va_rowidx order)")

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
    res = run_chains(evs_by_cut)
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
    outs = {"": lgb_head(Xtr, ytr, names, Xev), "_rawpm": Xev[:, names.index("pm_dot")].astype(np.float64)}
    os.makedirs(f"{D}/l1", exist_ok=True)
    for suf, val in outs.items():
        pe = np.full(nRe, np.nan); pe[rows_ev - nRt] = val                    # eval.npz row order
        assert len(pe) == 529390 and (SMOKE or np.isfinite(pe).all()) and np.isfinite(pe[rows_ev - nRt]).all()
        np.save(f"{D}/l1/{OUTN}{suf}_ev.npy", pe)
        log(f"saved {D}/l1/{OUTN}{suf}_ev.npy (eval.npz row order), scored {np.isfinite(pe).sum()}, mean {np.nanmean(pe):.4f}")
    np.save(f"{D}/l1/mg_l7_Rev.npy", np.arange(nRe))
    log(f"saved {D}/l1/mg_l7_Rev.npy")
