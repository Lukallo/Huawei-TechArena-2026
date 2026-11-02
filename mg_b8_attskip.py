"""loop-magpie B8: attention-weighted skips in the signed-ALS fit (docs/LOOP_magpie/QUEUE.md B8, BIGSTEP.md Round 3).
A copy of mg_l14_sph.py (L14 L1-sphere; copied, not imported) with ONE change in fit(): each skip cell's weight is
multiplied by g_ui / mean(g) (mean over the skip cells of that fit), g from the exposure model of impressions of slates
with e_ts < cut only (asserted; label-free). Everything else is mg_l14_sph.py verbatim; the defaults are L14 b0
(K=24 SPH=8 SPH_MODE=end W0=0 ANC=0.3 WSNC=0.1 INIT=svd WS=0.1 LAM=3 SW=20 A=0.3) and SKIPW=none reproduces b0 exactly.

  SKIPW=none (default): b0.
  SKIPW=lift  SKIPA=a  : g = lift^a, lift = P(i shown to u) / P(i shown) = Mhat_ui * nnz / (r_u * c_i), Mhat = rank-LIFTK
                         (8) truncated SVD of the binary pre-cutoff impression matrix (unique shown pairs), r_u / c_i its
                         row / column sums, clipped 0.2-5 (Fable R4 V3 recipe; V3 used a = -1 on all cells). Pairs whose
                         user or item has no pre-cutoff impression (history-only positives) get lift 1.
  SKIPW=excos SKIPA=a  : g = (0.5 + 1.5 sigmoid(z))^a, z = ex_cos standardised over the skip cells; ex_cos = r5b_expo.py's
                         definition (k=24 SVD of the row/col^0.5-normalised binary impression matrix, unit item factors,
                         user profile = mean factor over the user's impression rows, factor 0 dropped), built from the
                         pre-cutoff impressions only (r5b_expo additionally adds the scored target slate; a skip cell is a
                         pre-cutoff impression, so it is in the base already).
  SKIPPOS=1            : (lift only; the V3 replica) the positive cells get lift^a / mean too (default 0: clicks unweighted).
  Duplicate skip pairs: the multiplier is constant per (u, i) and is applied after the SKAGG aggregation, so the cell
  target is unchanged and only its weight moves.
  MODE=raw additionally writes data/<OUTN>_rawcos_va.npy (raw cosf, pool va_rowidx order; NaN outside a SMOKE subset).
  MODE=cmp (no fit): CMP_CTRL=<control rawcos> CMP_ARMS="name=<rawcos> ..." [CMP_NEG="name ..." negative controls]
                     [HGREF=<kept l15_l14hg val scores> HGREF_ROWS=<its row ids>] [CMP_REF="auc,within,rho"]:
                     per arm AUC / within-AUC / delta within vs the control with a paired event bootstrap (200 draws) /
                     within Spearman vs the control, the r6_rg blend and HGREF; REPRO line for the control vs CMP_REF;
                     VERDICT B8: PASS (best non-negative-control arm >= +0.0030 within) / PARK (+0.0010..+0.0030) /
                     DEAD (< +0.0010); BEST line (arm env) for the head step.
  B8 env: SKIPW, SKIPA, SKIPPOS, LIFTK, CMP_*, HGREF, HGREF_ROWS.

mg_l14_sph.py's own description follows (unchanged).
L14: L1-sphere. Signed observed-only ALS (mg_l1_sals.py, copied, not imported) with the item factors
denoised onto the 8-dim unit sphere and L1's ridge users re-solved against the sphere items; L1's LightGBM head and
columns unchanged, plus riders (queue item L14, docs/LOOP_magpie/QUEUE.md).

  SPH=0              : plain L1 (K = KFIT everywhere).
  SPH=8 SPH_MODE=end : run the L1 sweeps at K (16 / 24), then centre Q on the observed items, keep the top-SPH principal
                       axes (SVD of the centred observed rows), unit-normalise (Q8), one more ridge user solve against Q8
                       (G is SPH x SPH; fold-in / pvar / history columns / head run unchanged at K = SPH). Extra item
                       columns i_qnorm0 = ||Q|| before projection and i_qres = ||Qc - Q8_unnorm Vt8|| (dropped residual).
  SPH=8 SPH_MODE=every: spherical (projected) ALS at K = SPH (asserted K == SPH): the init and every item solve are
                       centred on the observed items and unit-normalised; i_qnorm0 = ||Q|| of the last unprojected solve.
  Items with no observed cell at the cutoff keep Q = 0 (cos 0, as L1); observed rows are unit norm (asserted).
  W0 (default 0)     : weak-zero eALS prior: every solve adds W0 * F'F (F = the fixed factor, all rows) to each normal
                       matrix (every unobserved cell a zero target at weight W0; target 0 adds nothing to b).
  ANC / WSNC         : target / weight of skips from NO-CLICK slates (default A / WS = plain L1). The flag of a skip row
                       is its own (pre-cutoff) event's click indicator. Duplicate skip pairs: weight-averaged target and
                       SKAGG=mean (default; = L1 exactly when ANC=A, WSNC=WS) or SKAGG=sum of the row weights.
  IVAR=1 (default)   : item posterior variance from the item normal matrices after the final user solve: ivar =
                       p_f' Gi^-1 p_f, tvar = pvar + ivar, dot_lcb = dotf - sqrt(tvar); slate-relative versions of
                       dot_lcb and ivar. (BIAS=1 needs SPH=0 and IVAR=0.)

  MODE=raw  : fit at the VAL_DAY=4 cutoff, raw fold-in columns on the pool rows (report only).
  MODE=head : day-4 fit FIRST, raw columns reported on the pool rows (AUC / within-AUC / within Spearman vs the r6_rg
              blend, rglgb and the L1 head file L1REF if given) before the head; then train frames TRDAYS (events in
              [c, c + 1 day), c = day cutoff), LightGBM NSEED x NR. Writes data/<OUTN>_va.npy (head),
              data/<OUTN>_rawcos_va.npy, data/<OUTN>_rawdot_va.npy (raw cosf / dotf), all in pool va_rowidx order, and
              the row files data/mg_l1_Rva.npy and data/<OUTN>_Rva.npy (= va_rowidx).
  MODE=final: eval events appended to the train arrays (as mg_l1_sals.py MODE=final); frames TRDAYS (default 1..6),
              scoring cutoff 27 Jan. Writes data/l1/<OUTN>_ev.npy (eval.npz row order) + data/l1/mg_l1_Rev.npy.
  SMOKE=1   : SW 2, SMOKE_N events per frame / scored set (whole slates; fits use all data), one train day, NR 20,
              1 seed. Outputs get the suffix _smoke and hold NaN outside the subset (not gateable). Minutes.
  env: DATA_DIR, POOL, MODE, SMOKE, SMOKE_N, K, A, LAM, WS, SW, BIAS, HCUT, INIT, SEED, SPH, SPH_MODE, W0, ANC, WSNC,
       SKAGG, IVAR, TRDAYS, NR, NSEED, NT, FIT_NT, L1REF, OUTN, TAG, QLOAD
  QLOAD (L23, default off): path template with {c} (= the cutoff timestamp) of externally built sphere items
                       (mg_l23_qavg.py, NI x K float32, written from fits at that cutoff only). Needs K == SPH, SPH_MODE=end.
                       fit() builds the data as usual, then skips the init / sweeps / end projection, takes Q from the file
                       (nonzero rows asserted unit norm, zero rows = no item vector) and continues at the final user solve.
Leak: the fit at cutoff c reads only impressions/labels of slates with e_ts < c and history entries with h_ts < c
(asserted: no eval row and no row of a scored slate is inside a fit); the projection, the W0 Gram and Gi are functions of
that fit only; the no-click flag of a skip row comes from its own pre-cutoff event. Every scored event has e_ts >= c
(asserted) and adds only its own slate and its own history (h_ts < c with HCUT=1). Head rows at c' use the c' fit.
Labels of scored rows are read for log lines only; eval dummy labels never enter a fit or a frame.
"""
import os
E = os.environ.get
FIT_NT = int(E("FIT_NT", 4))
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):   # BLAS threads (before numpy import)
    os.environ.setdefault(_v, str(FIT_NT))
import time
import numpy as np
import scipy.sparse as sp
from scipy.stats import rankdata
from sklearn.metrics import roc_auc_score

D = E("DATA_DIR", "data"); C4 = 1737676800; C3 = C4 - 86400; C7 = C4 + 3 * 86400; DAY = 86400
MODE = E("MODE", "raw"); assert MODE in ("raw", "head", "final", "lib", "cmp"), MODE   # lib: mg_head.py adapter import
SMOKE = int(E("SMOKE", 0)); SMOKE_N = int(E("SMOKE_N", 2000))
# B8: defaults = L14 b0 (mg_l15_driver.sh L14CFG)
KFIT = int(E("K", 24)); A = float(E("A", 0.3)); LAM = float(E("LAM", 3.0))
WS = float(E("WS", 0.1)); SW = int(E("SW", 2 if SMOKE else 20)); BIAS = int(E("BIAS", 0)); HCUT = int(E("HCUT", 1))
INIT = E("INIT", "svd"); SEED = int(E("SEED", 0))
SPH = int(E("SPH", 8)); SPH_MODE = E("SPH_MODE", "end"); W0P = float(E("W0", 0.0))
ANC = float(E("ANC", 0.3)); WSNC = float(E("WSNC", 0.1)); SKAGG = E("SKAGG", "mean"); IVAR = int(E("IVAR", 1))
SKIPW = E("SKIPW", "none"); SKIPA = float(E("SKIPA", 0.0)); SKIPPOS = int(E("SKIPPOS", 0)); LIFTK = int(E("LIFTK", 8))
LCLIP = (0.2, 5.0)
assert SKIPW in ("none", "lift", "excos"), SKIPW
assert SKIPW != "none" or (SKIPA == 0 and not SKIPPOS), "SKIPW=none takes no SKIPA / SKIPPOS"
assert not SKIPPOS or SKIPW == "lift", "SKIPPOS=1 is the lift (V3) replica only"
assert SPH_MODE in ("end", "every") and SKAGG in ("mean", "sum") and W0P >= 0 and WSNC >= 0 and WS > 0
assert SPH == 0 or (0 < SPH <= KFIT), "SPH must be 0 or <= K"
if SPH and SPH_MODE == "every":
    assert KFIT == SPH, "SPH_MODE=every runs the whole fit at K = SPH"
assert not (BIAS and (SPH or IVAR)), "BIAS=1 needs SPH=0 and IVAR=0"
QLOAD = E("QLOAD", "")                        # L23 hook: external sphere items per cutoff (default off)
assert not QLOAD or (SPH and KFIT == SPH and SPH_MODE == "end" and not BIAS), "QLOAD needs K == SPH, SPH_MODE=end"
K = SPH if SPH else KFIT                      # dimension of the factors the columns are built from
_trd = ("3" if MODE != "final" else "6") if SMOKE else ("3" if MODE != "final" else "1,2,3,4,5,6")
TRDAYS = [int(x) for x in E("TRDAYS", _trd).split(",")]
NT = int(E("NT", 6)); NSEED = int(E("NSEED", 1))
NR = int(E("NR", 20 if SMOKE else (300 if MODE == "head" else 600)))
OUTN = E("OUTN", "mg_b8") + ("_smoke" if SMOKE else "")
_skw = "" if SKIPW == "none" else f"_skw{SKIPW}{SKIPA:g}" + ("p" if SKIPPOS else "")
TAG = E("TAG", f"K{KFIT}_sph{SPH}{SPH_MODE if SPH else ''}_w0{W0P}_anc{ANC}_{WSNC}_A{A}_L{LAM}_W{WS}_{INIT}" + _skw
        + ("_smoke" if SMOKE else ""))
t0 = time.time()


def log(*a):
    print(*a, f"[{time.time()-t0:.0f}s]", flush=True)


log(f"L14 MODE {MODE} SMOKE {SMOKE} K {KFIT} -> {K} SPH {SPH} {SPH_MODE} W0 {W0P} A {A} WS {WS} ANC {ANC} WSNC {WSNC} "
    f"SKAGG {SKAGG} IVAR {IVAR} LAM {LAM} SW {SW} INIT {INIT} BIAS {BIAS} HCUT {HCUT} | TRDAYS {TRDAYS} NR {NR} "
    f"NSEED {NSEED} NT {NT} FIT_NT {FIT_NT} OUTN {OUTN}" + (f" QLOAD {QLOAD}" if QLOAD else "")
    + f" | B8 SKIPW {SKIPW} SKIPA {SKIPA} SKIPPOS {SKIPPOS} LIFTK {LIFTK}")

# ---------------------------------------------------------------- data (eval events appended in MODE=final, as mg_l1)
z = np.load(f"{D}/train.npz")
r_ev, r_user, r_item, r_click = z["r_ev"], z["r_user"], z["r_item"], z["r_click"]
e_user, e_ts, e_tb, e_dt, h_off, h_item, h_ts = z["e_user"], z["e_ts"], z["e_tb"], z["e_dt"], z["h_off"], z["h_item"], z["h_ts"]
NU, NI = 54456, 50000
nEt, nRt = len(e_user), len(r_ev)
if MODE == "final":
    # The eval events are appended to the train arrays (shared user/item vocab from convert.py): fit(c) only reads rows
    # with e_ts < c <= C7 (eval events are all >= C7, so never in a fit; their r_click is a dummy 0) and history entries
    # with h_ts < c (eval users' pre-cutoff clicks included).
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
ev_clk = np.bincount(r_ev, weights=r_click.astype(np.float64), minlength=nE_all) > 0   # event had a click (pre-cutoff
#   events only are ever looked up inside a fit; eval events' dummy 0 never is, asserted in fit)
rk = lambda v: rankdata(v) / len(v)

if MODE in ("raw", "head", "cmp"):
    PZ = np.load(E("POOL", "C:/Users/luka/magpie_pool/pool_r6_rg.npz"))
    y = PZ["y_va"].astype(np.int8); ri = PZ["va_rowidx"].astype(np.int64)
    BW = {'tsfx24g': 1, 'mnlx_lsf_k24_seed0': 4, 'mnlx_tsf_k16_seed0': 5, 'mnlx_tsf_k20_seed0': 3, 'mnlx_warm_k12_seed0': 2,
          'tsfxw14g': 1, 'tsfx20g': 2, 'tsfx16g': 8, 'lsfx24g': 6, 'rglgb': 16}
    blend = rk(sum(BW[n] * rk(PZ[f"va_{n}"]) for n in BW)); rg = PZ["va_rglgb"]
    assert len(ri) == 479090 and len(y) == len(ri)
    pev = r_ev[ri[::10]]                                      # pool rows are grouped by event, 10 each
    assert (r_ev[ri].reshape(-1, 10) == pev[:, None]).all() and len(np.unique(pev)) == len(pev)
    assert (r_click[ri] == y).all() and e_ts[pev].min() >= C4, "pool label / row alignment"
    l1ref = None
    if E("L1REF"):
        l1ref = np.load(E("L1REF")).astype(np.float64); assert l1ref.shape == (479090,), l1ref.shape
        log(f"L1REF {E('L1REF')} loaded (pool va_rowidx order)")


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


def report(name, s):
    """pool-order scores; NaN rows (SMOKE subset) are dropped event-wise."""
    m = np.isfinite(s); mm = m.reshape(-1, 10)
    assert (mm.all(1) == mm.any(1)).all(), "partial events in report"
    ss, yy = s[m], y[m]
    txt = (f"{name:34s} AUC {roc_auc_score(yy, ss):.5f} within-AUC {within_auc(ss, yy):.4f} | within Spearman vs blend "
           f"{within_spearman(ss, blend[m]):.4f} vs rglgb {within_spearman(ss, rg[m]):.4f}")
    if l1ref is not None:
        txt += f" vs L1 {within_spearman(ss, l1ref[m]):.4f}"
    log(txt + (f" (rows {m.sum()})" if not m.all() else ""))


def to_pool(Xrows, vals):
    pos = np.full(len(r_ev), -1, np.int64); pos[Xrows] = np.arange(len(Xrows))
    j = pos[ri]; out = np.full(len(ri), np.nan); ok = j >= 0
    out[ok] = vals[j[ok]]
    if not SMOKE:
        assert ok.all()
    return out


def sphere(Q, obs):
    """centre on the observed rows, unit-normalise them, zero the unobserved rows."""
    mu = Q[obs].mean(0)
    Qs = np.zeros_like(Q); Qs[obs] = Q[obs] - mu
    nr = np.linalg.norm(Qs[obs], axis=1)
    bad = nr < 1e-9
    if bad.any():   # degenerate row exactly at the centre: any unit vector (measure-zero case)
        tmp = Qs[obs]; tmp[bad] = 0; tmp[bad, 0] = 1; Qs[obs] = tmp; nr[bad] = 1
    Qs[obs] /= nr[:, None]
    return Qs


def check_sphere(Q, obs, where):
    nr = np.linalg.norm(Q, axis=1)
    assert np.abs(nr[obs] - 1).max() < 1e-4 and (nr[~obs] == 0).all(), f"sphere rows not unit norm ({where})"


def _q(v):
    return "/".join(f"{x:.2f}" for x in np.quantile(v, [0.1, 0.25, 0.5, 0.75, 0.9]))


def cell_weights(cu, ci, ce, cut, skp, pos):
    """B8: weight multipliers g / mean(g) for the skip cells skp (and, SKIPPOS=1, the positive cells pos) from the
    impressions (u = cu, i = ci) of pre-cutoff slates only. Labels are never read here."""
    from scipy.sparse.linalg import svds
    assert len(ce) and (e_ts[ce] < cut).all(), "B8 exposure input at/after the cutoff"
    key = np.unique(cu.astype(np.int64) * NI + ci)                     # shown (user, item) pairs, binary
    Mu, Mi = key // NI, key % NI
    M = sp.csr_matrix((np.ones(len(key)), (Mu, Mi)), shape=(NU, NI))
    r = np.asarray(M.sum(1)).ravel(); cc = np.asarray(M.sum(0)).ravel(); nnz = float(len(key))
    su, si = skp // NI, skp % NI
    CH = 1_000_000
    if SKIPW == "lift":
        Ul, sl, Vl = svds(M, k=LIFTK, random_state=0)
        Us = Ul * sl[None, :]; VlT = np.ascontiguousarray(Vl.T)

        def lift(u, i):
            out = np.ones(len(u))
            for s in range(0, len(u), CH):
                uu, ii = u[s:s + CH], i[s:s + CH]
                mh = (Us[uu] * VlT[ii]).sum(1)
                ok = (r[uu] > 0) & (cc[ii] > 0)
                out[s:s + CH] = np.where(ok, mh * nnz / np.maximum(r[uu] * cc[ii], 1.0), 1.0)
            return np.clip(out, *LCLIP)
        ls = lift(su, si); g = ls ** SKIPA
        txt = (f"lift k{LIFTK} on skip cells q10/25/50/75/90 {_q(ls)} (Fable R4 V3 cells: 0.64/0.78/0.89/1.04/1.37), "
               f"at clip lo {np.mean(ls <= LCLIP[0]):.3f} hi {np.mean(ls >= LCLIP[1]):.3f}")
    else:   # excos: r5b_expo.exposure_feats' item factors and user profile on the pre-cutoff impressions
        Mn = sp.diags(1 / np.maximum(r, 1) ** 0.5) @ M @ sp.diags(1 / np.maximum(cc, 1) ** 0.5)
        _, s_, Vt = svds(Mn.astype(np.float64), k=24, random_state=0)
        o = np.argsort(-s_); Fi = Vt[o].T * np.sqrt(s_[o]); Fi = Fi / (np.linalg.norm(Fi, axis=1, keepdims=True) + 1e-9)
        Mc = sp.csr_matrix((np.ones(len(cu)), (cu.astype(np.int64), ci.astype(np.int64))), shape=(NU, NI))  # row counts
        nb = np.asarray(Mc.sum(1)).ravel()
        eu = np.asarray(Mc @ Fi) / np.maximum(nb, 1)[:, None]
        eun = np.linalg.norm(eu[:, 1:], axis=1) + 1e-9
        ex = np.empty(len(su))
        for s in range(0, len(su), CH):
            uu, ii = su[s:s + CH], si[s:s + CH]
            ex[s:s + CH] = (eu[uu, 1:] * Fi[ii, 1:]).sum(1) / eun[uu]
        z = (ex - ex.mean()) / (ex.std() + 1e-12)
        g = (0.5 + 1.5 / (1 + np.exp(-z))) ** SKIPA
        txt = f"ex_cos on skip cells q10/25/50/75/90 {_q(ex)} mean {ex.mean():.3f} sd {ex.std():.3f}"
    g = g / g.mean()
    assert np.isfinite(g).all() and (g > 0).all()
    gp = None
    if SKIPPOS:
        lp = lift(pos // NI, pos % NI); gp = lp ** SKIPA; gp = gp / gp.mean()
        txt += f"; positive cells lift q {_q(lp)}"
    log(f"  B8 cut {cut}: SKIPW {SKIPW} a {SKIPA}: {txt}; skip weight multiplier q10/25/50/75/90 {_q(g)} max {g.max():.2f} "
        f"(impression pairs {len(key)}, skip cells {len(skp)})")
    return g, gp


def fit(cut, evs=None, seed=SEED):
    """signed ALS at cutoff `cut` (+ L14 sphere / W0 / split skips / item posterior). evs = events scored with this fit."""
    pre_row = (e_ts < cut)[r_ev]
    assert not pre_row[nRt:].any(), "eval rows inside a fit"
    if evs is not None:
        assert not pre_row[ev_rows[evs].ravel()].any(), "a scored slate inside a fit"
    pidx = np.where(pre_row)[0]
    cu, ci, cc, ce = r_user[pidx], r_item[pidx], r_click[pidx], r_ev[pidx]
    hk = h_ts < cut
    pos = np.unique(np.concatenate([hu[hk].astype(np.int64) * NI + h_item[hk], cu[cc == 1].astype(np.int64) * NI + ci[cc == 1]]))
    # skips: rows of clicked slates (-A, WS) and of no-click slates (-ANC, WSNC); duplicate pairs aggregated
    sm = cc == 0
    skey = cu[sm].astype(np.int64) * NI + ci[sm]
    snc = ~ev_clk[ce[sm]]
    st = np.where(snc, -ANC, -A); sw = np.where(snc, WSNC, WS)
    skp, inv = np.unique(skey, return_inverse=True)
    wsum = np.bincount(inv, sw, len(skp)); nrep = np.bincount(inv, minlength=len(skp))
    tavg = np.bincount(inv, sw * st, len(skp)) / np.maximum(wsum, 1e-12)
    wagg = wsum if SKAGG == "sum" else wsum / nrep
    keep = ~np.isin(skp, pos) & (wagg > 0)
    skp, tavg, wagg = skp[keep], tavg[keep], wagg[keep]
    wpos = np.ones(len(pos))
    if SKIPW != "none":   # B8: per-cell weight multiplier (constant per pair: the aggregated target is unchanged)
        g, gp = cell_weights(cu, ci, ce, cut, skp, pos)
        wagg = wagg * g
        if gp is not None:
            wpos = gp
    U = np.concatenate([pos // NI, skp // NI]).astype(np.int32); I = np.concatenate([pos % NI, skp % NI]).astype(np.int32)
    T = np.concatenate([np.ones(len(pos)), tavg])
    Wt = np.concatenate([wpos, wagg])
    Wu = sp.csr_matrix((Wt, (U, I)), shape=(NU, NI)); WTu = sp.csr_matrix((Wt * T, (U, I)), shape=(NU, NI))
    assert Wu.nnz == len(U), "duplicate cells"
    Wi = Wu.T.tocsr(); WTi = WTu.T.tocsr()
    obs = np.diff(Wi.indptr) > 0                            # items with >= 1 observed cell before the cutoff
    rng = np.random.default_rng(seed)

    def solve(Wm, WTm, F, n):
        Z = (F[:, :, None] * F[:, None, :]).reshape(len(F), -1)
        G = np.asarray(Wm @ Z).reshape(n, F.shape[1], F.shape[1]); b = np.asarray(WTm @ F)
        G[:, np.arange(F.shape[1]), np.arange(F.shape[1])] += LAM
        if W0P > 0:
            G += W0P * (F.T @ F)[None]
        return np.linalg.solve(G, b[:, :, None])[:, :, 0], G, b

    KF = KFIT
    Q = rng.normal(0, 0.1, (NI, KF)); bi = np.zeros(NI); P = np.zeros((NU, KF)); bu = np.zeros(NU)
    if INIT == "svd" and not QLOAD:  # warm start from the truncated SVD of the signed (w*t) matrix
        from scipy.sparse.linalg import svds
        _, sv, vt = svds(WTu.astype(np.float64), k=KF, random_state=seed)
        Q = vt.T * np.sqrt(sv)[None, :] + rng.normal(0, 1e-3, (NI, KF))
    every = SPH and SPH_MODE == "every"
    qnorm0 = None
    if every:
        Q = sphere(Q, obs)
    for s in range(0 if QLOAD else SW):
        if BIAS:   # user solve: [p, b_u] against [q, 1], target t - b_i
            Wb = WTu - Wu.multiply(bi[None, :]).tocsr()
            X, G, b = solve(Wu, Wb, np.hstack([Q, np.ones((NI, 1))]), NU); P, bu = X[:, :KF], X[:, KF]
            Wb = WTi - Wi.multiply(bu[None, :]).tocsr()
            X, _, _ = solve(Wi, Wb, np.hstack([P, np.ones((NU, 1))]), NI); Q, bi = X[:, :KF], X[:, KF]
        else:
            P, G, b = solve(Wu, WTu, Q, NU)
            Q, _, _ = solve(Wi, WTi, P, NI)
            if every:
                qnorm0 = np.linalg.norm(Q, axis=1)
                Q = sphere(Q, obs); check_sphere(Q, obs, f"sweep {s}")
    cnt_x = {}
    if SPH and SPH_MODE == "end" and not QLOAD:
        Qn0 = np.linalg.norm(Q, axis=1)
        mu = Q[obs].mean(0); Qc = Q[obs] - mu
        _, svals, Vt = np.linalg.svd(Qc, full_matrices=False)
        Q8u = Qc @ Vt[:SPH].T
        qres = np.zeros(NI); qres[obs] = np.linalg.norm(Qc - Q8u @ Vt[:SPH], axis=1)
        Qp = np.zeros((NI, SPH)); Qp[obs] = Q8u
        Q = sphere(Qp, obs)    # Q8u is already centred (projection of centred rows); sphere() re-centres (mean ~0)
        log(f"  sphere-end cut {cut}: singular values {np.round(svals, 2).tolist()}, kept {SPH} "
            f"({(svals[:SPH] ** 2).sum() / (svals ** 2).sum():.3f} of the variance)")
        cnt_x = dict(i_qnorm0=Qn0, i_qres=qres)
    elif every:
        cnt_x = dict(i_qnorm0=qnorm0 if qnorm0 is not None else np.zeros(NI))
    if QLOAD:   # L23: items from the file built at this same cutoff; users / G / b / Gi / counts below as usual
        qp = QLOAD.format(c=cut)
        assert not (MODE == "final" and "_val_" in os.path.basename(qp)) and not (MODE == "head" and "_final_" in os.path.basename(qp)), \
            f"QLOAD file {qp} built for the other mode (final fits append the eval history)"
        Q = np.load(qp).astype(np.float64)
        assert Q.shape == (NI, K) and np.isfinite(Q).all(), (qp, Q.shape)
        qnz = np.linalg.norm(Q, axis=1) > 0.5
        check_sphere(Q, qnz, f"QLOAD {qp}")
        log(f"  QLOAD cut {cut}: {qp}: item rows {int(qnz.sum())} (observed here {int(obs.sum())}, observed with a zero "
            f"row {int((obs & ~qnz).sum())}, rows outside the observed set {int((qnz & ~obs).sum())})")
    elif SPH:
        check_sphere(Q, obs, "final"); assert Q.shape == (NI, K)
    # final user normal matrices against the final Q (for fold-in and posterior variance)
    if BIAS:
        Wb = WTu - Wu.multiply(bi[None, :]).tocsr()
        X, G, b = solve(Wu, Wb, np.hstack([Q, np.ones((NI, 1))]), NU); P, bu = X[:, :KF], X[:, KF]
    else:
        P, G, b = solve(Wu, WTu, Q, NU)
    Gi_inv = None
    if IVAR:   # item posterior covariance under the final users (ridge + W0, observed cells)
        _, Gi, _ = solve(Wi, WTi, P, NI)
        Gi_inv = np.linalg.inv(Gi).astype(np.float32); del Gi
    cnt = dict(u_clk=np.bincount(pos // NI, minlength=NU), u_skip=np.bincount(skp // NI, minlength=NU),
               i_clk=np.bincount(pos % NI, minlength=NI), i_skip=np.bincount(skp % NI, minlength=NI),
               i_rclk=np.bincount(ci[cc == 1], minlength=NI), i_rimp=np.bincount(ci, minlength=NI),
               i_hist=np.bincount(h_item[hk], minlength=NI))
    cnt.update(cnt_x)
    assert np.isfinite(P).all() and np.isfinite(Q).all() and np.isfinite(G).all()
    log(f"fit cut {cut}: obs {len(U)} (pos {len(pos)}, skip {len(skp)}, no-click-slate skip rows {int(snc.sum())}/{len(snc)}) "
        f"items observed {int(obs.sum())} K {KFIT}->{K} SPH {SPH} {SPH_MODE} W0 {W0P} LAM {LAM} SW {SW} | "
        f"|p| median {np.median(np.linalg.norm(P, axis=1)):.3f}")
    return dict(P=P.astype(np.float32), Q=Q.astype(np.float32), G=G.astype(np.float32), b=b.astype(np.float32),
                bu=bu, bi=bi, pos=pos, skp=skp, skp_w=wagg, skp_t=tavg, cnt=cnt, cut=cut, Gi_inv=Gi_inv)


def event_features(F, evs, raw_only=False):
    """columns for the 10 rows of each event in evs (order: ev_rows[evs].ravel()). fold-in uses the event's own history
    with cut <= h_ts < e_ts (a no-op with HCUT=1); history columns use the event's own history (h_ts < cut with HCUT=1)."""
    P, Q, G, b, cut = F["P"], F["Q"], F["G"], F["b"], F["cut"]
    assert len(evs) and e_ts[evs].min() >= cut, "scored event before its cutoff"
    qn = Q / (np.linalg.norm(Q, axis=1, keepdims=True) + 1e-6)
    KK = G.shape[1]
    Qa = np.hstack([Q, np.ones((NI, 1), np.float32)]) if BIAS else Q
    Za = (Qa[:, :, None] * Qa[:, None, :]).reshape(NI, -1)
    out = []
    for s in range(0, len(evs), 20000):
        Ev = evs[s:s + 20000]; nE = len(Ev); u = e_user[Ev]
        rows = ev_rows[Ev].ravel(); it = r_item[rows]; er = np.repeat(np.arange(nE), 10)
        lo, hi = h_off[Ev], h_off[Ev + 1]; ln = hi - lo
        hidx = np.concatenate([np.arange(a, c) for a, c in zip(lo, hi)]) if ln.sum() else np.zeros(0, np.int64)
        he = np.repeat(np.arange(nE), ln); hit = h_item[hidx]; hts = h_ts[hidx]
        if HCUT:  # val pool / eval rows never carry post-cutoff history, so train rows drop it too; fold-in is a no-op
            keep = hts < cut
            he, hit, hts = he[keep], hit[keep], hts[keep]; ln = np.bincount(he, minlength=nE)
        # fold-in: post-cutoff own history clicks, not already a positive pre-cutoff pair (dedupe per event)
        m = hts >= cut
        key = np.unique(he[m].astype(np.int64) * NI + hit[m]); fe = (key // NI).astype(np.int64); fi = (key % NI).astype(np.int32)
        fcode = u[fe].astype(np.int64) * NI + fi
        newp = ~np.isin(fcode, F["pos"]); fe, fi, fcode = fe[newp], fi[newp], fcode[newp]
        # each new positive adds w=1, t=1; if it was a skip (w_s, t_s), remove that cell's contribution
        js = np.searchsorted(F["skp"], fcode); js = np.minimum(js, max(len(F["skp"]) - 1, 0))
        wasskip = (F["skp"][js] == fcode) if len(F["skp"]) else np.zeros(len(fcode), bool)
        w_s = np.where(wasskip, F["skp_w"][js] if len(F["skp"]) else 0, 0.0)
        t_s = np.where(wasskip, F["skp_t"][js] if len(F["skp"]) else 0, 0.0)
        wq = np.ones(len(fe)) - w_s; wt = np.ones(len(fe)) - w_s * t_s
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
        # user posterior variance q' Ge^-1 q
        Gu_inv = np.linalg.inv(Ge)
        qa = Qa[it]
        q3 = qa.reshape(nE, 10, -1); c["pvar"] = np.einsum("ejk,ekl,ejl->ej", q3, Gu_inv, q3).ravel()
        c["pnorm"] = np.linalg.norm(pf, axis=1)[er]; c["qnorm"] = np.linalg.norm(Q[it], axis=1)
        c["dot_ucb"] = c["dotf"] + np.sqrt(np.maximum(c["pvar"], 0))
        if IVAR:   # item posterior variance p_f' Gi^-1 p_f
            pfe = pf[er].astype(np.float32)
            c["ivar"] = np.einsum("rk,rkl,rl->r", pfe, F["Gi_inv"][it], pfe)
            c["tvar"] = np.maximum(c["pvar"], 0) + np.maximum(c["ivar"], 0)
            c["dot_lcb"] = c["dotf"] - np.sqrt(c["tvar"])
        c["nfold"] = nf[er].astype(np.float32)
        # history-mean of q, last click, max/mean cos to history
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
        c["dt_last"] = np.where(ln > 0, (e_ts[Ev] - lts) / 3600.0, -1)[er]
        mx = np.full(len(rows), -2.0, np.float32); smc = np.zeros(len(rows), np.float32); same = np.zeros(len(rows), np.float32)
        for j in range(10):
            rj = np.arange(nE) * 10 + j
            rr = np.repeat(rj, ln)          # row index for each history entry of the event
            cs = (qn[it[rr]] * qn[hit]).sum(1)
            np.maximum.at(mx, rr, cs); np.add.at(smc, rr, cs); np.add.at(same, rr, (it[rr] == hit).astype(np.float32))
        c["hmax_cos"] = np.where(ln[er] > 0, mx, 0); c["hmean_cos2"] = smc / np.maximum(ln[er], 1); c["h_same"] = same
        cn = F["cnt"]
        c["u_clk"] = cn["u_clk"][u][er]; c["u_skip"] = cn["u_skip"][u][er]
        c["i_clk"] = cn["i_clk"][it]; c["i_skip"] = cn["i_skip"][it]; c["i_hist"] = cn["i_hist"][it]
        c["i_rimp"] = cn["i_rimp"][it]; c["i_ctr"] = (cn["i_rclk"][it] + 0.5) / (cn["i_rimp"][it] + 8)
        for nm in ("i_qnorm0", "i_qres"):
            if nm in cn:
                c[nm] = cn[nm][it]
        c["e_tb"] = e_tb[Ev][er]; c["e_dt"] = e_dt[Ev][er]
        # slate-relative versions
        rel = ["dotf", "cosf", "hmean_cos", "hmax_cos", "dot_ucb", "pvar", "last_cos", "i_ctr", "qnorm"]
        rel += (["dot_lcb", "ivar"] if IVAR else []) + (["i_qnorm0"] if "i_qnorm0" in cn else [])
        for nm in rel:
            M = c[nm].reshape(nE, 10).astype(np.float64)
            c[nm + "_dmax"] = (M - M.max(1, keepdims=True)).ravel()
            c[nm + "_dmean"] = (M - M.mean(1, keepdims=True)).ravel()
            c[nm + "_rk"] = (rankdata(M, axis=1) / 10).ravel()
            if nm in ("dotf", "cosf", "dot_ucb"):
                lse = np.log(np.exp(M - M.max(1, keepdims=True)).sum(1, keepdims=True)) + M.max(1, keepdims=True)
                c[nm + "_sm"] = (M - lse).ravel(); c[nm + "_lse"] = np.repeat(lse.ravel(), 10)
        assert all(len(v) == len(rows) for v in c.values())
        out.append(c)
        log(f"  features {s + nE}/{len(evs)} events")
    names = list(out[0])
    X = np.column_stack([np.concatenate([o[n] for o in out]).astype(np.float32) for n in names])
    rows = ev_rows[evs].ravel()
    assert X.shape == (len(rows), len(names)) and len(set(names)) == len(names)
    bad = [n for j, n in enumerate(names) if not np.isfinite(X[:, j]).all()]
    assert not bad, f"non-finite columns {bad}"
    return X, names, rows


def pick(evs, seed):
    """SMOKE: a sorted random subset of SMOKE_N events (whole slates)."""
    if not SMOKE or len(evs) <= SMOKE_N:
        return evs
    return np.sort(np.random.default_rng(seed).choice(evs, SMOKE_N, replace=False))


def lgb_head(Xtr, ytr, names, Xsc, yown=None):
    import lightgbm as lgb
    prm = dict(objective="binary", learning_rate=0.05, num_leaves=63, min_data_in_leaf=20 if SMOKE else 200,
               feature_fraction=0.8, bagging_fraction=0.8, bagging_freq=1, lambda_l2=1.0, verbose=-1, num_threads=NT)
    preds = []
    for sd in range(NSEED):
        prm["seed"] = sd
        bst = lgb.train(prm, lgb.Dataset(Xtr, ytr, feature_name=names), NR)
        p = bst.predict(Xsc); preds.append(rk(p) if MODE == "final" else p)
        log(f"seed {sd} done" + (f": AUC (own rows) {roc_auc_score(yown, p):.5f}" if yown is not None and len(np.unique(yown)) > 1 else ""))
    imp = sorted(zip(bst.feature_importance("gain"), names), reverse=True)[:20]
    log("top gain: " + ", ".join(f"{n} {g:.0f}" for g, n in imp))
    return np.mean(preds, 0)


if MODE == "raw":
    pev_s = pick(pev, 99)
    F = fit(C4, pev_s)
    X, names, rows = event_features(F, pev_s, raw_only=True)
    for j, n in enumerate(names):
        report(f"{TAG} {n}", to_pool(rows, X[:, j].astype(np.float64)))
    np.save(f"{D}/{OUTN}_rawcos_va.npy", to_pool(rows, X[:, names.index("cosf")].astype(np.float64)))
    log(f"saved {D}/{OUTN}_rawcos_va.npy (raw cosf, pool va_rowidx order)")

if MODE == "cmp":
    def ev_within(s):
        """per clicked event (exactly one click, all 10 rows finite): within-AUC of s."""
        S = s.reshape(-1, 10); Y = y.reshape(-1, 10)
        has = (Y.sum(1) == 1) & np.isfinite(S).all(1)
        Sh, Yh = S[has], Y[has]; pos_ = (Sh * Yh).sum(1, keepdims=True)
        out = np.full(len(S), np.nan)
        out[has] = ((Sh < pos_).sum(1) + 0.5 * ((Sh == pos_).sum(1) - 1)) / 9
        return out

    hg = None
    if E("HGREF"):
        hv = np.load(E("HGREF")).astype(np.float64); hr = np.load(E("HGREF_ROWS")).astype(np.int64)
        assert hv.shape == hr.shape, (hv.shape, hr.shape)
        o = np.argsort(hr); j = np.searchsorted(hr[o], ri); j = np.minimum(j, len(hr) - 1)
        okh = hr[o][j] == ri
        hg = np.where(okh, hv[o][j], np.nan)
        log(f"HGREF {E('HGREF')}: pool rows covered {okh.mean():.4f}")
    ctrl = np.load(E("CMP_CTRL")).astype(np.float64); assert ctrl.shape == (479090,), ctrl.shape
    wc = ev_within(ctrl)
    arms = [a.split("=", 1) for a in E("CMP_ARMS", "").split()]
    neg = set(E("CMP_NEG", "").split())
    rng = np.random.default_rng(0)

    def wsp(a, b):
        m = (np.isfinite(a) & np.isfinite(b)).reshape(-1, 10).all(1)
        if not m.any():
            return float("nan")
        return within_spearman(a.reshape(-1, 10)[m].ravel(), b.reshape(-1, 10)[m].ravel())

    def line(nm, s):
        m = np.isfinite(s)
        return (f"{nm:14s} AUC {roc_auc_score(y[m], s[m]):.5f} within {np.nanmean(ev_within(s)):.4f} rho blend "
                f"{wsp(s, blend):.4f} rho rglgb {wsp(s, rg):.4f}" + (f" rho l15_l14hg {wsp(s, hg):.4f}" if hg is not None else ""))
    lc = line("control", ctrl); log(lc)
    if E("CMP_REF"):
        ra, rw, rr_ = [float(x) for x in E("CMP_REF").split(",")]
        m = np.isfinite(ctrl)
        ga, gw, gr = roc_auc_score(y[m], ctrl[m]), np.nanmean(wc), wsp(ctrl, blend)
        ok = abs(ga - ra) <= 2e-5 and abs(gw - rw) <= 1e-4 and abs(gr - rr_) <= 1e-4
        log(f"{'REPRO_OK' if ok else 'REPRO_MISMATCH'}: control AUC {ga:.5f} within {gw:.4f} rho blend {gr:.4f} vs b0 "
            f"{ra} / {rw} / {rr_}" + ("" if ok else " (the control is not L14 b0: check the config before reading arms)"))
    best = None
    for nm, pth in arms:
        s = np.load(pth).astype(np.float64); assert s.shape == ctrl.shape, (pth, s.shape)
        wa = ev_within(s); m = np.isfinite(wa) & np.isfinite(wc); d = wa[m] - wc[m]
        bs = np.array([d[rng.integers(0, len(d), len(d))].mean() for _ in range(200)])
        log(line(nm, s) + f" | d within {d.mean():+.5f} (boot 200: sd {bs.std():.5f}, 95% {np.quantile(bs, 0.025):+.5f}"
            f"..{np.quantile(bs, 0.975):+.5f}, P>0 {np.mean(bs > 0):.2f}; events {m.sum()}) rho vs control {wsp(s, ctrl):.4f}"
            + (" [negative control]" if nm in neg else ""))
        if nm in neg:
            log(f"  {'HARNESS_OK' if d.mean() < 0 else 'HARNESS_WARN'}: negative control {nm} d within {d.mean():+.5f} "
                f"(Fable R4 V3, a=-1 on all cells: -0.0064)")
        elif best is None or d.mean() > best[1]:
            best = (nm, d.mean())
    if best is not None:
        v = "PASS" if best[1] >= 0.0030 else ("PARK" if best[1] >= 0.0010 else "DEAD")
        log(f"VERDICT B8: {v} best arm {best[0]} d within {best[1]:+.5f} (PASS >= +0.0030, PARK +0.0010..+0.0030, DEAD < +0.0010)")
        log(f"BEST {best[0]}")

if MODE == "head":
    # 1. day-4 fit first: raw read on the pool rows before any head work
    pev_s = pick(pev, 99)
    F4 = fit(C4, pev_s)
    Xva, names_va, rows_va = event_features(F4, pev_s); del F4
    yva = r_click[rows_va]
    rawcos = to_pool(rows_va, Xva[:, names_va.index("cosf")].astype(np.float64))
    rawdot = to_pool(rows_va, Xva[:, names_va.index("dotf")].astype(np.float64))
    for n in ["cosf", "dotf", "dot0", "hmean_cos", "dot_lcb", "cosf_sm", "i_qnorm0", "i_qres", "ivar"]:
        if n in names_va:
            report(f"raw {n}", to_pool(rows_va, Xva[:, names_va.index(n)].astype(np.float64)))
    np.save(f"{D}/{OUTN}_rawcos_va.npy", rawcos); np.save(f"{D}/{OUTN}_rawdot_va.npy", rawdot)
    # 2. train frames strictly before the val cutoff
    Xs, ys = [], []
    for d in TRDAYS:
        assert 1 <= d <= 3, "head mode trains on frames strictly before the VAL_DAY=4 cutoff"
        cd = C4 - (4 - d) * DAY
        tr_ev = pick(np.where((e_ts >= cd) & (e_ts < cd + DAY))[0], d)
        assert len(tr_ev) and e_ts[tr_ev].max() < C4
        Fd = fit(cd, tr_ev)
        Xd, names, rows_tr = event_features(Fd, tr_ev); del Fd
        assert names == names_va, "train / val column mismatch"
        Xs.append(Xd); ys.append(r_click[rows_tr].astype(np.int8)); log(f"frame day {d}: {len(tr_ev)} events")
    Xtr = np.vstack(Xs); ytr = np.concatenate(ys); del Xs
    log(f"train rows {len(ytr)} ctr {ytr.mean():.4f}, {len(names)} cols")
    sv = to_pool(rows_va, lgb_head(Xtr, ytr, names, Xva, yva))
    report(f"L14 head {OUTN}", sv)
    assert sv.shape == (479090,) and (SMOKE or np.isfinite(sv).all())
    np.save(f"{D}/{OUTN}_va.npy", sv); np.save(f"{D}/mg_l1_Rva.npy", ri); np.save(f"{D}/{OUTN}_Rva.npy", ri)
    log(f"saved {D}/{OUTN}_va.npy, {D}/{OUTN}_rawcos_va.npy, {D}/{OUTN}_rawdot_va.npy, {D}/mg_l1_Rva.npy, "
        f"{D}/{OUTN}_Rva.npy (pool va_rowidx order)")

if MODE == "final":
    Xs, ys = [], []
    for d in TRDAYS:
        assert 1 <= d <= 6, d
        cd = C4 + (d - 4) * DAY
        tr_ev = pick(np.where((e_ts >= cd) & (e_ts < min(cd + DAY, C7)))[0], d)
        assert len(tr_ev) and tr_ev.max() < nEt                # frames never contain eval events
        Fd = fit(cd, tr_ev)
        Xd, names, rows_tr = event_features(Fd, tr_ev); del Fd
        Xs.append(Xd); ys.append(r_click[rows_tr].astype(np.int8)); log(f"frame day {d}: {len(tr_ev)} events")
    Xtr = np.vstack(Xs); ytr = np.concatenate(ys); del Xs
    log(f"train rows {len(ytr)} ctr {ytr.mean():.4f}, {len(names)} cols")
    ev_s = pick(np.arange(nEt, nE_all), 99)
    F7 = fit(C7, ev_s)
    Xev, nev, rows_ev = event_features(F7, ev_s); del F7
    assert nev == names and (rows_ev >= nRt).all()
    nRe = len(r_ev) - nRt
    pe = np.full(nRe, np.nan); pe[rows_ev - nRt] = lgb_head(Xtr, ytr, names, Xev)    # eval.npz row order
    assert len(pe) == 529390 and (SMOKE or np.isfinite(pe).all()) and np.isfinite(pe[rows_ev - nRt]).all()
    os.makedirs(f"{D}/l1", exist_ok=True)
    np.save(f"{D}/l1/{OUTN}_ev.npy", pe); np.save(f"{D}/l1/mg_l1_Rev.npy", np.arange(nRe))
    log(f"saved {D}/l1/{OUTN}_ev.npy (eval.npz row order, scored {np.isfinite(pe).sum()}) + {D}/l1/mg_l1_Rev.npy; "
        f"eval mean rank {np.nanmean(pe):.4f}")
