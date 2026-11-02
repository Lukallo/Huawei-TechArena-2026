"""loop-magpie L12: observed-only hierarchical Poisson factorisation with an impression-count offset (closed-form CAVI)
+ own LightGBM head (queue item L12, docs/LOOP_magpie/QUEUE.md).
Self-written numpy/scipy from Gopalan, Hofman & Blei (2015), "Scalable Recommendation with Hierarchical Poisson
Factorization", with the exposure offset added; data load / frame columns / MODE=head|final plumbing copied from
mg_l7_bpmf.py and mg_l1_sals.py (not imported).

  Cells at cutoff c (observed only; a (u, i) cell exists iff it had >= 1 exposure before c):
    train slates with e_ts < c, aggregated per (u, i):  n_ui = impressions, y_ui = clicks (duplicate shows add up)
    history log entries with h_ts < c, de-duplicated on (u, i, h_ts) (every event repeats its user's last <= 20 clicks):
      h_ui = distinct history clicks. HDUP=max (default): extra = max(h_ui - y_ui, 0) (history clicks that are the same
      clicks as logged train clicks are not counted twice); HDUP=add: extra = h_ui. y_ui += extra, n_ui += extra (each
      extra history click = one shown-and-clicked exposure).
  Model:  y_ui ~ Poisson(n_ui * theta_u . beta_i)  for observed cells only (n_ui = 0 cells contribute nothing);
          theta_uk ~ Gamma(HA, xi_u),  xi_u ~ Gamma(HAP, HAP / HBP);   beta_ik ~ Gamma(HC, eta_i),  eta_i ~ Gamma(HCP, HCP / HDP)
          (shape, rate). Auxiliary z_uik ~ Poisson(n_ui theta_uk beta_ik), y_ui = sum_k z_uik.
  CAVI (closed form; q(theta_uk) = Gamma(gs, gr), q(beta_ik) = Gamma(ls, lr), q(xi_u) = Gamma(ks, kr),
  q(eta_i) = Gamma(ts, tr), q(z_ui) = Mult(y_ui, phi_ui)); the offset n_ui cancels in phi and enters only the rates:
    phi_uik  propto exp(psi(gs_uk) - log gr_uk + psi(ls_ik) - log lr_ik)            (cells with y_ui > 0 only)
    gs_uk = HA + sum_i y_ui phi_uik ;   gr_uk = E[xi_u] + sum_i n_ui E[beta_ik]       (Ncsr @ E[beta], observed cells)
    ks_u  = HAP + K HA (const) ;        kr_u  = HAP / HBP + sum_k E[theta_uk]
    ls_ik = HC + sum_u y_ui phi_uik ;   lr_ik = E[eta_i] + sum_u n_ui E[theta_uk]     (with the NEW theta)
    ts_i  = HCP + K HC (const) ;        tr_i  = HCP / HDP + sum_k E[beta_ik]
  Order per iteration (HPF Alg. 1): phi from the current q -> users (gs, gr, kr) -> items (ls, lr, tr). ITERS iterations.
  Users / items without cells keep prior-driven factors (rate = E[xi]/E[eta] only), i.e. popularity-only predictions.
  Columns per scored row (u, i): rate = E[theta_u . beta_i] (expected CTR per impression), rsd = sd[theta_u . beta_i]
  (independent Gammas: Var(xy) = E[x^2]E[y^2] - E[x]^2E[y]^2 summed over k), lograte, glrate = log sum_k exp(E log theta_uk
  + E log beta_ik) (the geometric-mean rate, phi's normaliser), pz = rate / rsd, ucb = rate + rsd, cos (L2-normalised
  E-factors), l1cos (topic-share overlap sum_k thetâ_k betâ_k with L1-normalised factors), tsum = sum_k E[theta_u],
  bsum = sum_k E[beta_i], xi = E[xi_u], eta = E[eta_i], cell n/y of the (u, i) pair before c; own-history cos (mean / max /
  last click) on the L2-normalised E[beta]; L1's fit-free counts / time context; slate-relative versions (dmax / dmean /
  rk; sm / lse for lograte and cos). LightGBM NSEED x NR.

  MODE=head : fits at the cutoffs of TRDAYS (frames: events in [c, c + 1 day), targets r_click) and at VAL_DAY=4 (pool
              rows), in parallel (fork pool, NJOBS). Writes data/<OUTN>_va.npy (head), data/<OUTN>_rawrate_va.npy (raw
              E[theta.beta]), data/<OUTN>_rawcos_va.npy (raw cos), all in pool va_rowidx order, and data/<OUTN>_Rva.npy
              (= va_rowidx).
  MODE=final: eval events appended to the train arrays (as mg_l1_sals.py MODE=final); frames TRDAYS (default 1..6),
              scoring cutoff 27 Jan. Writes data/l1/<OUTN>_ev.npy, data/l1/<OUTN>_rawrate_ev.npy (eval.npz row order)
              and data/l1/mg_l12_Rev.npy (= arange(529390)).
  SMOKE=1   : K 8, 6 CAVI iterations, SMOKE_N events per frame / scored set (whole slates; fits use all data), one train
              day, NR 20, 1 LightGBM seed, no cache. Outputs get the suffix _smoke and hold NaN outside the subset (not
              gateable). Minutes.
  env: DATA_DIR, POOL, MODE, SMOKE, SMOKE_N, K, ITERS, HA, HAP, HBP, HC, HCP, HDP, INITN, SEED, HDUP (max|add), CHC,
       LOGE, TRDAYS, NR, NSEED, LR, LEAVES, MINDATA, NT, NJOBS, FIT_NT, CACHE, OUTN
Leak: the fit at cutoff c reads only impressions/labels of slates with e_ts < c and history entries with h_ts < c
(asserted: no eval row can enter a fit, and no row of a scored slate is a cell source). Scored events have e_ts >= c
(asserted): their rows are only scored, never fitted; a scored row adds only its own 10-item slate and its own history
entries with h_ts < c (HCUT=1 as L1, so no fold-in is needed: every pre-cutoff history click is already a cell of the fit).
Head training rows at cutoff c' use the c' fit. Labels of scored rows are read for log lines only. Eval dummy labels never
enter a fit or a frame.
"""
import os
E = os.environ.get
SMOKE = int(E("SMOKE", 0))
FIT_NT = int(E("FIT_NT", 2))
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):   # BLAS threads per fit process (before numpy)
    os.environ.setdefault(_v, str(FIT_NT))
import time
import multiprocessing as mp
import numpy as np
import scipy.sparse as sp
from scipy.special import digamma, logsumexp
from scipy.stats import rankdata
from sklearn.metrics import roc_auc_score

D = E("DATA_DIR", "data"); C4 = 1737676800; C7 = C4 + 3 * 86400; DAY = 86400
MODE = E("MODE", "head"); assert MODE in ("head", "final", "lib"), MODE   # lib: mg_head.py adapter import, runs nothing
SMOKE_N = int(E("SMOKE_N", 2000))
K = int(E("K", 8 if SMOKE else 24))
ITERS = int(E("ITERS", 6 if SMOKE else 60))
HA = float(E("HA", 0.3)); HAP = float(E("HAP", 0.3)); HBP = float(E("HBP", 1.0))
HC = float(E("HC", 0.3)); HCP = float(E("HCP", 0.3)); HDP = float(E("HDP", 1.0))
INITN = float(E("INITN", 0.01)); SEED = int(E("SEED", 0))
HDUP = E("HDUP", "max"); assert HDUP in ("max", "add"), HDUP
CHC = int(E("CHC", 1_000_000))                 # cells per phi chunk
QCHK = int(E("QCHK", 0 if SMOKE else 1))      # end-of-fit quality guard on labelled non-val cutoffs (within-AUC floor)
LOGE = int(E("LOGE", 1 if SMOKE else 10))
assert K >= 2 and ITERS >= 1 and min(HA, HAP, HBP, HC, HCP, HDP) > 0 and INITN >= 0
NT = int(E("NT", 16))
NR = int(E("NR", 20 if SMOKE else (800 if MODE == "head" else 880))); NSEED = int(E("NSEED", 1 if SMOKE else 3))
LR = float(E("LR", 0.05)); LEAVES = int(E("LEAVES", 63)); MINDATA = int(E("MINDATA", 20 if SMOKE else 200))
_trd = ("3" if MODE == "head" else "6") if SMOKE else ("1,2,3" if MODE == "head" else "1,2,3,4,5,6")
TRDAYS = [int(x) for x in E("TRDAYS", _trd).split(",")]
NJOBS = int(E("NJOBS", len(TRDAYS) + 1))
_CACHE_ENV = str(E("CACHE", 0 if SMOKE else 1)); CACHE = int(_CACHE_ENV) if _CACHE_ENV.isdigit() else (0 if SMOKE else 1)   # drivers may pass CACHE=<dir> (mg_l9): treat as default
OUTN = E("OUTN", "mg_l12") + ("_smoke" if SMOKE else "")
TAG = (f"K{K}_it{ITERS}_a{HA}_{HAP}_{HBP}_c{HC}_{HCP}_{HDP}_n{INITN}_h{HDUP}_sd{SEED}_{MODE}" + ("_smoke" if SMOKE else ""))
CH = 20000                                     # events per feature chunk
t0 = time.time()


def log(*a):
    print(*a, f"[{time.time()-t0:.0f}s]", flush=True)


log(f"L12 MODE {MODE} SMOKE {SMOKE} K {K} ITERS {ITERS} a {HA} a' {HAP} b' {HBP} c {HC} c' {HCP} d' {HDP} INITN {INITN} "
    f"SEED {SEED} HDUP {HDUP} | TRDAYS {TRDAYS} NR {NR} NSEED {NSEED} LR {LR} | NJOBS {NJOBS} FIT_NT {FIT_NT} NT {NT} "
    f"CACHE {CACHE} OUTN {OUTN}")

# ---------------------------------------------------------------- data (as mg_l7_bpmf.py)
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
assert set(np.unique(r_click[:nRt]).tolist()) <= {0, 1}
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
        txt += f" vs raw rate {within_spearman(ss, ref[m]):.4f}"
    log(txt + (f" (rows {m.sum()})" if not m.all() else ""))


def to_pool(Xrows, vals):
    pos = np.full(len(r_ev), -1, np.int64); pos[Xrows] = np.arange(len(Xrows))
    j = pos[ri]; out = np.full(len(ri), np.nan); ok = j >= 0
    out[ok] = vals[j[ok]]
    if not SMOKE:
        assert ok.all()
    return out


# ---------------------------------------------------------------- observed cells (y = clicks, n = exposures) at cutoff c
def build(cut, evs):
    pre_row = (e_ts < cut)[r_ev]
    assert not pre_row[nRt:].any(), "eval rows inside a fit"
    assert not pre_row[ev_rows[evs].ravel()].any(), "a scored slate inside a fit"
    idx = np.where(pre_row)[0]
    tcode = r_user[idx].astype(np.int64) * NI + r_item[idx]
    tc, inv = np.unique(tcode, return_inverse=True); inv = inv.ravel()
    t_imp = np.bincount(inv, minlength=len(tc)).astype(np.float64)
    t_clk = np.bincount(inv, weights=r_click[idx].astype(np.float64), minlength=len(tc))
    hk = np.where(h_ts < cut)[0]
    hcode = hu[hk].astype(np.int64) * NI + h_item[hk]; hts = h_ts[hk]
    o = np.lexsort((hts, hcode)); hc, ht = hcode[o], hts[o]
    first = np.ones(len(hc), bool)
    if len(hc) > 1:
        first[1:] = (hc[1:] != hc[:-1]) | (ht[1:] != ht[:-1])
    nh_raw = len(hc); hc = hc[first]                                   # distinct (u, i, h_ts), sorted by code
    hpc, hcnt = np.unique(hc, return_counts=True)
    allc = np.union1d(tc, hpc)
    Y = np.zeros(len(allc)); Nn = np.zeros(len(allc))
    jt = np.searchsorted(allc, tc); assert (allc[jt] == tc).all()
    Y[jt] += t_clk; Nn[jt] += t_imp
    jh = np.searchsorted(allc, hpc); assert (allc[jh] == hpc).all()
    extra = np.maximum(hcnt - Y[jh], 0.0) if HDUP == "max" else hcnt.astype(np.float64)
    Y[jh] += extra; Nn[jh] += extra
    assert (Nn >= 1).all() and (Y >= 0).all() and (Y <= Nn).all()
    U = (allc // NI).astype(np.int32); I = (allc % NI).astype(np.int32)
    return dict(U=U, I=I, Y=Y, N=Nn, n_rows=len(idx), n_tcells=len(tc), n_hraw=nh_raw, n_hdist=len(hc),
                n_hpairs=len(hpc), n_extra=float(extra.sum()))


def rowdot(A_, ui, B_, ii, ch=2_000_000):
    out = np.empty(len(ui))
    for s in range(0, len(ui), ch):
        out[s:s + ch] = np.einsum("nk,nk->n", A_[ui[s:s + ch]], B_[ii[s:s + ch]])
    return out


# ---------------------------------------------------------------- CAVI (one cutoff; worker)
def fit(task):
    cut, evs = task
    path = f"{D}/mg_l12_cache/c{cut}_{TAG}.npz"
    if CACHE and os.path.exists(path):
        R = dict(np.load(path)); assert R["gs"].shape == (NU, K) and R["ls"].shape == (NI, K)
        # the cache must be THIS cutoff's fit: its cells must be exactly the cells build() makes at this cutoff now
        Mc = build(cut, evs)
        assert ("cut" not in R or int(R["cut"]) == cut) and np.array_equal(R["Uc"], Mc["U"]) and \
            np.array_equal(R["Ic"], Mc["I"]) and np.allclose(R["Nc"], Mc["N"]) and np.allclose(R["Yc"], Mc["Y"]), f"stale cache {path}"
        R["cut"] = np.int64(cut)
        print(f"  fit cut {cut}: loaded {path}", flush=True)
        return cut, R
    t1 = time.time()
    assert e_ts[evs].min() >= cut, "scored event before its cutoff"
    rng = np.random.default_rng([SEED, cut])
    M = build(cut, evs)
    U, I, Y, Nn = M["U"], M["I"], M["Y"], M["N"]
    nz = Y > 0; Uy, Iy, Yy = U[nz], I[nz], Y[nz]; ny = int(nz.sum()); assert ny > 0
    Nu = sp.csr_matrix((Nn, (U, I)), shape=(NU, NI)); Ni = Nu.T.tocsr()
    assert Nu.nnz == len(U), "duplicate cells"
    Au = sp.csr_matrix((np.ones(ny), (Uy, np.arange(ny))), shape=(NU, ny))   # sum over a user's clicked cells
    Ai = sp.csr_matrix((np.ones(ny), (Iy, np.arange(ny))), shape=(NI, ny))
    rows = ev_rows[evs].ravel(); ur = np.repeat(e_user[evs], 10); ir = r_item[rows]
    assert np.array_equal(ur, r_user[rows]), "scored rows misaligned"
    yr = r_click[rows].astype(np.int8) if cut < C7 else np.zeros(len(rows), np.int8)   # logging only, never fitted
    print(f"  fit cut {cut}: train rows {M['n_rows']} -> {M['n_tcells']} slate cells; history {M['n_hraw']} entries, "
          f"{M['n_hdist']} distinct, {M['n_hpairs']} pairs, {M['n_extra']:.0f} extra clicks ({HDUP}); cells {len(U)} "
          f"(y>0 {ny}), sum y {Y.sum():.0f} sum n {Nn.sum():.0f} (rate {Y.sum() / Nn.sum():.4f}); active users "
          f"{(np.diff(Nu.indptr) > 0).sum()} items {(np.diff(Ni.indptr) > 0).sum()}; {len(evs)} events scored "
          f"[{time.time()-t0:.0f}s]", flush=True)
    # init near the prior (HPF): shapes a + noise, rates at the prior mean of xi / eta + noise
    gs = HA + INITN * rng.random((NU, K)); gr = HBP + INITN * rng.random((NU, K))
    ls = HC + INITN * rng.random((NI, K)); lr = HDP + INITN * rng.random((NI, K))
    ks = HAP + K * HA; kr = ks / HBP + INITN * rng.random(NU)
    ts = HCP + K * HC; tr = ts / HDP + INITN * rng.random(NI)
    W = np.empty((ny, K), np.float32)
    for it in range(ITERS):
        Elt = digamma(gs) - np.log(gr); Elb = digamma(ls) - np.log(lr)
        for s in range(0, ny, CHC):                                     # phi * y on the clicked cells
            L = Elt[Uy[s:s + CHC]] + Elb[Iy[s:s + CHC]]
            L -= L.max(1, keepdims=True); np.exp(L, out=L)
            L *= (Yy[s:s + CHC] / L.sum(1))[:, None]
            W[s:s + CHC] = L
        del L
        # users
        Eb = ls / lr
        gs = HA + np.asarray(Au @ W, dtype=np.float64)
        gr = (ks / kr)[:, None] + np.asarray(Nu @ Eb)
        Et = gs / gr
        kr = HAP / HBP + Et.sum(1)
        # items (with the new theta)
        ls = HC + np.asarray(Ai @ W, dtype=np.float64)
        lr = (ts / tr)[:, None] + np.asarray(Ni @ Et)
        Eb = ls / lr
        tr = HCP / HDP + Eb.sum(1)
        assert np.isfinite(gs).all() and np.isfinite(gr).all() and np.isfinite(ls).all() and np.isfinite(lr).all(), (cut, it)
        assert (gr > 0).all() and (lr > 0).all()
        if it % LOGE == 0 or it == ITERS - 1:
            mu = rowdot(Et, U, Eb, I)
            ll = float((Y[nz] * np.log(Nn[nz] * mu[nz] + 1e-300)).sum() - (Nn * mu).sum())
            sr = rowdot(Et, ur, Eb, ir)
            assert abs(float(W.sum()) - float(Yy.sum())) < 1e-3 * max(1.0, float(Yy.sum())), "phi does not sum to y"
            aucr = within_auc(sr, yr)
            # prior share of the theta / beta Gamma rates (E[xi] / gr, E[eta] / lr) over rows with clicks: near 1 means the
            # hierarchical rate prior, not the data, sets the factors (topic signal washed out -> popularity-only rate)
            au = np.diff(Au.indptr) > 0; ai = np.diff(Ai.indptr) > 0
            psu = float(np.median((ks / kr)[au] / gr[au].mean(1))); psi = float(np.median((ts / tr)[ai] / lr[ai].mean(1)))
            print(f"  fit cut {cut} iter {it}: Poisson ll/cell {ll / len(U):.5f} | prior rate share users {psu:.3f} items {psi:.3f} "
                  f"| sum mu*n {float((Nn * mu).sum()):.0f} "
                  f"vs sum y {Y.sum():.0f} | E[xi] {float(np.median(ks / kr)):.3g} E[eta] {float(np.median(ts / tr)):.3g} | "
                  f"scored within-AUC rate {aucr:.4f} [{time.time()-t0:.0f}s]", flush=True)
    # quality guard, only on labelled cutoffs whose scored rows are head TRAINING rows (never the val pool / eval rows)
    if QCHK and MODE in ("head", "final") and cut < C7 and not (MODE == "head" and cut >= C4):   # not under mg_l9 (lib, LEAKTEST)
        assert aucr > 0.6, f"fit cut {cut}: scored within-AUC of the rate {aucr:.4f} <= 0.6 (QCHK=0 to override)"
    R = dict(gs=gs.astype(np.float32), gr=gr.astype(np.float32), ls=ls.astype(np.float32), lr=lr.astype(np.float32),
             Exi=(ks / kr).astype(np.float32), Eeta=(ts / tr).astype(np.float32), Uc=U, Ic=I,
             Yc=Y.astype(np.float32), Nc=Nn.astype(np.float32), cut=np.int64(cut))
    print(f"  fit cut {cut} done: {ITERS} iterations, {time.time() - t1:.0f}s [{time.time()-t0:.0f}s]", flush=True)
    if CACHE:
        os.makedirs(f"{D}/mg_l12_cache", exist_ok=True); np.savez(path, **R)
    return cut, R


def run_fits(evs_by_cut):
    tasks = [(c, evs_by_cut[c]) for c in sorted(evs_by_cut, reverse=True)]
    log(f"{len(tasks)} fits, NJOBS {NJOBS}")
    res = {}
    if NJOBS <= 1:
        for t in tasks:
            c, R = fit(t); res[c] = R
    else:   # fork: workers inherit the module arrays copy-on-write; one fit per child process
        with mp.get_context("fork").Pool(min(NJOBS, len(tasks)), maxtasksperchild=1) as pool:
            for c, R in pool.imap_unordered(fit, tasks, chunksize=1):
                res[c] = R
    assert len(res) == len(tasks)
    for c, _ in tasks:      # each returned fit carries its own cutoff
        assert int(res[c]["cut"]) == c, f"fit result mismatch at {c}"
    return res


# ---------------------------------------------------------------- frame columns (context copied from mg_l7_bpmf.py, HCUT=1)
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
    assert not pre_row[nRt:].any()
    cu, ci, cc = r_user[pre_row], r_item[pre_row], r_click[pre_row]
    hk = h_ts < cut
    pos = np.unique(np.concatenate([hu[hk].astype(np.int64) * NI + h_item[hk], cu[cc == 1].astype(np.int64) * NI + ci[cc == 1]]))
    skp = np.unique(cu[cc == 0].astype(np.int64) * NI + ci[cc == 0]); skp = skp[~np.isin(skp, pos)]
    return dict(u_clk=np.bincount(pos // NI, minlength=NU), u_skip=np.bincount(skp // NI, minlength=NU),
                i_clk=np.bincount(pos % NI, minlength=NI), i_skip=np.bincount(skp % NI, minlength=NI),
                i_rclk=np.bincount(ci[cc == 1], minlength=NI), i_rimp=np.bincount(ci, minlength=NI),
                i_hist=np.bincount(h_item[hk], minlength=NI))


def ctx_cols(cut, evs, qn):
    """fit-free context (L1/L6/L7) + own-history cos from the E[beta] item vectors."""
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


def rate_cols(R, evs):
    """HPF row columns for the 10 rows of each event in evs (order ev_rows[evs].ravel())."""
    gs, gr, ls, lr = (R[n].astype(np.float64) for n in ("gs", "gr", "ls", "lr"))
    assert gs.shape == (NU, K) and ls.shape == (NI, K)
    Et = gs / gr; Eb = ls / lr
    E2t = gs * (gs + 1) / gr ** 2; E2b = ls * (ls + 1) / lr ** 2
    Elt = digamma(gs) - np.log(gr); Elb = digamma(ls) - np.log(lr)
    tn = Et / (np.linalg.norm(Et, axis=1, keepdims=True) + 1e-12); bn = Eb / (np.linalg.norm(Eb, axis=1, keepdims=True) + 1e-12)
    tsum = Et.sum(1); bsum = Eb.sum(1); t1 = Et / tsum[:, None]; b1 = Eb / bsum[:, None]
    cellc = R["Uc"].astype(np.int64) * NI + R["Ic"]
    assert (np.diff(cellc) > 0).all(), "cells not sorted / unique"
    out = []
    for s in range(0, len(evs), CH):
        E_ = evs[s:s + CH]; nE = len(E_); u = e_user[E_]
        rows = ev_rows[E_].ravel(); it = r_item[rows]; uu = np.repeat(u, 10)
        c = {}
        c["rate"] = (Et[uu] * Eb[it]).sum(1)
        var = (E2t[uu] * E2b[it] - (Et[uu] * Eb[it]) ** 2).sum(1)
        c["rsd"] = np.sqrt(np.maximum(var, 0))
        c["lograte"] = np.log(c["rate"] + 1e-12)
        c["glrate"] = logsumexp(Elt[uu] + Elb[it], axis=1)
        c["pz"] = c["rate"] / (c["rsd"] + 1e-12); c["ucb"] = c["rate"] + c["rsd"]
        c["cos"] = (tn[uu] * bn[it]).sum(1); c["l1cos"] = (t1[uu] * b1[it]).sum(1)
        c["tsum"] = tsum[uu]; c["bsum"] = bsum[it]; c["xi"] = R["Exi"][uu]; c["eta"] = R["Eeta"][it]
        code = uu.astype(np.int64) * NI + it; j = np.searchsorted(cellc, code); j = np.minimum(j, len(cellc) - 1)
        hit = cellc[j] == code
        c["cell_n"] = np.where(hit, R["Nc"][j], 0); c["cell_y"] = np.where(hit, R["Yc"][j], 0)
        out.append(c)
    return {n: np.concatenate([o[n] for o in out]) for n in out[0]}, (bn / 1.0).astype(np.float32)


def frame(cut, evs, res):
    R = res.pop(cut)
    rows = ev_rows[evs].ravel(); nE = len(evs)
    c, qn = rate_cols(R, evs)
    assert all(len(v) == len(rows) for v in c.values())
    c.update(ctx_cols(cut, evs, qn))
    add_rel(c, nE, ["rate", "lograte", "glrate", "rsd", "pz", "ucb", "cos", "l1cos", "bsum", "hmean_cos", "hmax_cos",
                    "last_cos", "i_ctr"], sm=("lograte", "glrate", "cos"))
    names = list(c)
    X = np.column_stack([np.asarray(c[n], dtype=np.float32) for n in names]); del c
    assert X.shape == (len(rows), len(names)) and len(set(names)) == len(names)
    bad = [n for j, n in enumerate(names) if not np.isfinite(X[:, j]).all()]
    assert not bad, f"non-finite columns {bad}"
    # alignment sanity (independent of rate_cols / ctx_cols): X row k must be row rows[k] of event evs[k // 10], and the
    # stacked cell_n / cell_y / i_rimp columns must match counts recomputed here from the raw pre-cutoff slate rows
    assert (r_ev[rows].reshape(nE, 10) == np.asarray(evs)[:, None]).all(), "frame rows not in ev_rows[evs] order"
    pre = np.where((e_ts < cut)[r_ev])[0]
    pc = np.sort(r_user[pre].astype(np.int64) * NI + r_item[pre]); pcy = np.sort((r_user[pre].astype(np.int64) * NI + r_item[pre])[r_click[pre] == 1])
    smp = np.random.default_rng(cut).choice(len(rows), min(len(rows), 20000), replace=False)
    sc = r_user[rows[smp]].astype(np.int64) * NI + r_item[rows[smp]]
    n_dir = np.searchsorted(pc, sc, "right") - np.searchsorted(pc, sc, "left")
    y_dir = np.searchsorted(pcy, sc, "right") - np.searchsorted(pcy, sc, "left")
    xn, xy = X[smp, names.index("cell_n")], X[smp, names.index("cell_y")]
    assert (xn >= n_dir - 1e-3).all() and np.allclose(xn - n_dir, xy - y_dir, atol=1e-3), "cell_n/cell_y misaligned"
    assert np.allclose(X[smp, names.index("i_rimp")], np.bincount(r_item[pre], minlength=NI)[r_item[rows[smp]]]), "i_rimp misaligned"
    # the rate column recomputed from this cutoff's factors with independent (r_user, r_item) indexing
    assert "cut" not in R or int(R["cut"]) == cut, "fit of another cutoff"
    s1 = smp[:1000]
    rr = ((R["gs"] / R["gr"]).astype(np.float64)[r_user[rows[s1]]] * (R["ls"] / R["lr"]).astype(np.float64)[r_item[rows[s1]]]).sum(1)
    assert np.allclose(X[s1, names.index("rate")], rr, rtol=1e-3, atol=1e-7), "rate misaligned"
    log(f"frame cut {cut}: {nE} events, {X.shape[1]} cols")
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
    assert C4 not in evs_by_cut
    evs_by_cut[C4] = pev_s
    res = run_fits(evs_by_cut)
    Xs, ys = [], []
    for d in TRDAYS:
        cd = C4 - (4 - d) * DAY
        Xd, names, rows_tr = frame(cd, evs_by_cut[cd], res)
        Xs.append(Xd); ys.append(r_click[rows_tr].astype(np.int8)); del Xd
    Xtr = np.vstack(Xs); ytr = np.concatenate(ys); del Xs
    log(f"train rows {len(ytr)} ctr {ytr.mean():.4f}, {len(names)} cols")
    R4 = res[C4]; Et4 = (R4["gs"] / R4["gr"]).astype(np.float64); Eb4 = (R4["ls"] / R4["lr"]).astype(np.float64); del R4
    Xva, nva, rows_va = frame(C4, pev_s, res)
    assert nva == names and not res, "train / val column mismatch or unused fits"
    yva = r_click[rows_va]
    rawrate = to_pool(rows_va, Xva[:, names.index("rate")].astype(np.float64))
    # pool-order check: 1,000 pool rows, E[theta].E[beta] straight from the day-4 factors at (r_user[ri], r_item[ri])
    ps = np.where(np.isfinite(rawrate))[0]; ps = np.random.default_rng(4).choice(ps, min(len(ps), 1000), replace=False)
    assert np.allclose(rawrate[ps], (Et4[r_user[ri[ps]]] * Eb4[r_item[ri[ps]]]).sum(1), rtol=1e-3, atol=1e-7), "pool rate misaligned"
    del Et4, Eb4
    report("raw rate E[theta.beta]", rawrate)
    for n in ["glrate", "cos", "l1cos", "ucb", "pz", "rsd"]:
        report(f"raw {n}", to_pool(rows_va, Xva[:, names.index(n)].astype(np.float64)), rawrate)
    rawcos = to_pool(rows_va, Xva[:, names.index("cos")].astype(np.float64))
    sv = to_pool(rows_va, lgb_head(Xtr, ytr, names, Xva, yva))
    report(f"L12 LightGBM head {OUTN}", sv, rawrate)
    assert sv.shape == (479090,) and (SMOKE or np.isfinite(sv).all())
    np.save(f"{D}/{OUTN}_va.npy", sv); np.save(f"{D}/{OUTN}_rawrate_va.npy", rawrate); np.save(f"{D}/{OUTN}_rawcos_va.npy", rawcos)
    np.save(f"{D}/{OUTN}_Rva.npy", ri)
    log(f"saved {D}/{OUTN}_va.npy, {D}/{OUTN}_rawrate_va.npy, {D}/{OUTN}_rawcos_va.npy, {D}/{OUTN}_Rva.npy (pool va_rowidx order)")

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
    outs = {"": lgb_head(Xtr, ytr, names, Xev), "_rawrate": Xev[:, names.index("rate")].astype(np.float64)}
    os.makedirs(f"{D}/l1", exist_ok=True)
    for suf, val in outs.items():
        pe = np.full(nRe, np.nan); pe[rows_ev - nRt] = val                    # eval.npz row order
        assert len(pe) == 529390 and (SMOKE or np.isfinite(pe).all()) and np.isfinite(pe[rows_ev - nRt]).all()
        np.save(f"{D}/l1/{OUTN}{suf}_ev.npy", pe)
        log(f"saved {D}/l1/{OUTN}{suf}_ev.npy (eval.npz row order), scored {np.isfinite(pe).sum()}, mean {np.nanmean(pe):.4f}")
    np.save(f"{D}/l1/mg_l12_Rev.npy", np.arange(nRe))
    log(f"saved {D}/l1/mg_l12_Rev.npy")
