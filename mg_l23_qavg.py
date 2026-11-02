#!/usr/bin/env python3
"""loop-magpie L23: Procrustes-averaged multi-estimator item basin on the 8-sphere (queue item L23,
docs/LOOP_magpie/QUEUE.md). Builds per-cutoff item files for mg_l14_sph.py's QLOAD hook; the user solve, columns and
head are L14's, unchanged.

  Members (each imported with MODE=lib, HCUT=1, exactly as mg_l9_adapters.py does; config forced below):
    l14 mg_l14_sph.py   K=24 SPH=8 SPH_MODE=end INIT=svd A=0.3 WS=0.1 ANC=0.3 WSNC=0.1 W0=0 LAM=3 SW=20 (= kept mg_l14_b0):
                        fit(c)["Q"] is already on the sphere = the ANCHOR.
    l8  mg_l8_pairfac.py K=16 LAM=3 WH=0.5 NOCLK=0 INIT=l1 SW=25 (JOB-magpie-6 defaults): fit(c)["Q"]; observed items =
                        items in >= 1 pair (winner or loser) or >= 1 pre-cutoff history click.
    l12 mg_l12_hpf.py   K=24 HA=0.3 HC=0.3 (JOB-magpie-12): CAVI fit, or the lineage cache L12_CACHE_DIR/c<cut>_<TAG with
                        _head|_final>.npz when present; vector = log(ls + 1e-6) (L12REP=ls, default; L12REP=eb: log E[beta]
                        = log(ls / lr)); observed items = items with >= 1 click cell (unclicked items have ls == HC exactly,
                        i.e. all the same point, so they are not item evidence).
  Projection (non-anchor members; copy of mg_l14_sph's end block): centre over the member's observed items, keep the top-8
  principal axes, unit-normalise; unobserved rows are zero.

  STEP=qfit  QMODE=val|final MEM=l14|l8|l12 DAYS=d,d,...   one member's fits at the cutoffs of DAYS (cut(d) = 24 Jan +
             (d - 4) days; d = 7 is the 27 Jan eval cutoff). QMODE=final appends the eval events first (as the members'
             MODE=final and mg_head.append_eval do), so eval users' pre-cutoff history enters the fits exactly as in
             mg_l14_sph MODE=final. Writes QDIR/mg_l23_<mem>_P8_<qmode>_c<cut>.npy (NI x 8 float32, projected, unaligned).
  STEP=qavg  QMODE=val  : for every day 1-4: Procrustes-align l8 / l12 to l14 over the items observed in both
             (U, _, Vt = svd(Qm[o].T @ Qa[o]); R = U @ Vt; reflections allowed), log the mean cos before / after over
             the shared items. Day-4 PRE-TEST (labels: the VAL_DAY=4 pool rows): each projected member through L14's
             ridge user solve (QLOAD hook, K=8) -> raw cosf on the pool rows: AUC, within-AUC, within rho vs the r6_rg
             blend / rglgb / mg_l14_b0 raw (L14RAW) / the anchor. A member enters the average iff within-AUC >= QMIN
             (0.775) and day-4 alignment cos in [CMIN, CMAX] = [0.6, 0.97] (QRULE=0: every member enters). Arms:
               w1  equal weights over l14 + entering members      w2  weights (within-AUC - 0.75)
               w1x / w2x  the same without l12
               l8, l12, l14  one member alone (the sphere rider; l14 = sanity copy of the anchor, rho vs b0 raw ~ 1)
             average: sum of weight x aligned rows over the members observing the item, renormalised to unit norm (a row
             whose members cancel, norm < 1e-3, takes the anchor's row); items no member observed stay zero. Writes
             QDIR/mg_l23_Q8_<arm>_val_c<cut>.npy for days 1-4, the day-4 pre-test of every arm ("average vs best member"),
             and QDIR/mg_l23_qavg_val.json (members, weights, pre-test numbers; final reuses it).
  STEP=qavg  QMODE=final: days 1-7, members / weights from mg_l23_qavg_val.json (no labels used), alignment logged per day;
             ARMS (default every arm in the json) -> QDIR/mg_l23_Q8_<arm>_final_c<cut>.npy.
  Heads: mg_l14_sph.py MODE=head|final K=8 SPH=8 SPH_MODE=end ... QLOAD=QDIR/mg_l23_Q8_<arm>_<qmode>_c{c}.npy (see
  JOB-magpie-L23 in docs/LOOP_magpie/JOBS_DRAFT.md); outputs exactly as mg_l14_sph / mg_l1_sals.
  SMOKE=1: members' smoke settings (L14 SW 2; L8 K 8 SW 2; L12 K 8 6 iterations, no cache), pre-test on SMOKE_N pool
  events; file names get _smoke. Not gateable.
  env: DATA_DIR, POOL, STEP, QMODE, MEM, DAYS, QDIR, L12_CACHE_DIR, L12REP, QMIN, CMIN, CMAX, QRULE, MEMBERS, ARMS, L14RAW,
       SMOKE, SMOKE_N, FIT_NT
Leak: every member fit at cutoff c reads only slates with e_ts < c and history with h_ts < c (each member's own asserts;
here also: every event scored at c (frames [c, c + 1 day), pool >= 24 Jan, eval >= 27 Jan) has e_ts >= c and is passed to
the fits that assert "no scored slate inside a fit"; QMODE=final asserts the appended eval rows never enter a fit). The
projection, rotation and average at c are functions of the c fits only (no labels). The pre-test reads day-4 pool labels;
the w2 weights and the member rule use them (three numbers chosen on VAL_DAY=4 = arm selection, like choosing an arm by its
gate). Files for cutoff c are named by c and by mode, and mg_l14_sph's hook asserts the mode.
"""
import os
E = os.environ.get
FIT_NT = int(E("FIT_NT", 2))
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):   # BLAS threads (before numpy import)
    os.environ.setdefault(_v, str(FIT_NT))
import importlib
import json
import time

import numpy as np
from scipy.stats import rankdata
from sklearn.metrics import roc_auc_score

D = E("DATA_DIR", "data"); C4 = 1737676800; C7 = C4 + 3 * 86400; DAY = 86400; NU, NI = 54456, 50000; SPH = 8
STEP = E("STEP", "qfit"); QMODE = E("QMODE", "val"); SMOKE = int(E("SMOKE", 0)); SMOKE_N = int(E("SMOKE_N", 2000))
assert STEP in ("qfit", "qavg") and QMODE in ("val", "final"), (STEP, QMODE)
QDIR = E("QDIR", f"{D}/mg_l23q"); SFX = "_smoke" if SMOKE else ""
QMIN = float(E("QMIN", 0.775)); CMIN = float(E("CMIN", 0.6)); CMAX = float(E("CMAX", 0.97)); QRULE = int(E("QRULE", 1))
L12REP = E("L12REP", "ls"); assert L12REP in ("ls", "eb")
MEMBERS = E("MEMBERS", "l14,l8,l12").split(","); assert MEMBERS[0] == "l14" and set(MEMBERS) <= {"l14", "l8", "l12"}
DAYS_ALL = [1, 2, 3, 4] if QMODE == "val" else [1, 2, 3, 4, 5, 6, 7]
DAYS = [int(x) for x in E("DAYS", ",".join(map(str, DAYS_ALL))).split(",")]
assert set(DAYS) <= set(DAYS_ALL), DAYS
os.makedirs(QDIR, exist_ok=True)
t0 = time.time()


def log(*a):
    print(*a, f"[{time.time()-t0:.0f}s]", flush=True)


def cut_of(d):
    return C4 + (d - 4) * DAY          # d = 7 -> C7


def pfile(mem, cut):
    return f"{QDIR}/mg_l23_{mem}_P8_{QMODE}_c{cut}{SFX}.npy"


def qfile_tmpl(arm, mode=None):
    return f"{QDIR}/mg_l23_Q8_{arm}_{mode or QMODE}_c{{c}}{SFX}.npy"


MEM_ENV = {
    "l14": ("mg_l14_sph", {"K": "24", "SPH": "8", "SPH_MODE": "end", "INIT": "svd", "A": "0.3", "WS": "0.1", "ANC": "0.3",
                           "WSNC": "0.1", "W0": "0", "LAM": "3", "SW": "2" if SMOKE else "20", "IVAR": "0", "BIAS": "0"}),
    "l8": ("mg_l8_pairfac", {"K": "8" if SMOKE else "16", "LAM": "3", "WH": "0.5", "NOCLK": "0", "INIT": "l1",
                             "SW": "2" if SMOKE else "25"}),
    "l12": ("mg_l12_hpf", {"K": "8" if SMOKE else "24", "HA": "0.3", "HC": "0.3", "CACHE": "0"}),
}


def import_member(mem, env_extra=None):
    mod, env = MEM_ENV[mem]
    os.environ["MODE"] = "lib"; os.environ["HCUT"] = "1"
    for k, v in {**env, **(env_extra or {})}.items():
        os.environ[k] = v
    os.environ.pop("QLOAD", None)
    if env_extra and "QLOAD" in env_extra:
        os.environ["QLOAD"] = env_extra["QLOAD"]
    return importlib.import_module(mod)


def append_eval(M):
    """eval events appended to a lineage module's data globals (copy of mg_head.append_eval + the adapters' fix-ups)."""
    ev = np.load(f"{D}/eval.npz", allow_pickle=False)
    nEt, nRt, nHt = len(M.e_user), len(M.r_ev), len(M.h_item)
    assert ev["e_ts"].min() >= C7 and M.e_ts.max() < C7 and ev["h_off"][0] == 0 and M.h_off[-1] == nHt
    assert len(ev["r_ev"]) == 529390
    M.r_ev = np.concatenate([M.r_ev, ev["r_ev"].astype(np.int64) + nEt]); M.r_user = np.concatenate([M.r_user, ev["r_user"]])
    M.r_item = np.concatenate([M.r_item, ev["r_item"]])
    M.r_click = np.concatenate([M.r_click, np.zeros(len(ev["r_ev"]), M.r_click.dtype)])   # dummy: never read by a fit
    M.e_user = np.concatenate([M.e_user, ev["e_user"]]); M.e_ts = np.concatenate([M.e_ts, ev["e_ts"]])
    M.e_tb = np.concatenate([M.e_tb, ev["e_tb"]]); M.e_dt = np.concatenate([M.e_dt, ev["e_dt"]])
    M.h_off = np.concatenate([M.h_off[:-1], ev["h_off"] + nHt]); M.h_item = np.concatenate([M.h_item, ev["h_item"]])
    M.h_ts = np.concatenate([M.h_ts, ev["h_ts"]])
    M.ev_of_h = np.repeat(np.arange(len(M.e_user)), np.diff(M.h_off)).astype(np.int64); M.hu = M.e_user[M.ev_of_h]
    M.ord_ev = np.argsort(M.r_ev, kind="stable"); M.ev_rows = M.ord_ev.reshape(-1, 10)
    assert (M.ev_rows[nEt:] >= nRt).all() and (M.e_user[M.r_ev] == M.r_user).all()
    if hasattr(M, "nE_all"):
        M.nE_all = len(M.e_user)
    if hasattr(M, "ev_clk"):     # L14: no-click flag per event (only pre-cutoff train events are looked up in a fit)
        M.ev_clk = np.bincount(M.r_ev, weights=M.r_click.astype(np.float64), minlength=len(M.e_user)) > 0
    log(f"eval appended: {len(M.e_user) - nEt} events, {len(M.r_ev) - nRt} rows, {len(M.h_item) - nHt} history entries")
    return nEt, nRt


def scored_events(M, d, nEt):
    """events scored with the cutoff-d fit (every one has e_ts >= cut; passed to the fits' 'no scored slate' asserts)."""
    cut = cut_of(d)
    if QMODE == "final" and d == 7:
        evs = np.arange(nEt, len(M.e_user))
    else:
        hi = C7 if (QMODE == "val" and d == 4) else min(cut + DAY, C7)
        evs = np.where((M.e_ts >= cut) & (M.e_ts < hi))[0]
        assert (evs < nEt).all(), "a train frame / pool set with eval events"
    assert len(evs) and M.e_ts[evs].min() >= cut
    pre_row = (M.e_ts < cut)[M.r_ev]
    assert not pre_row[M.ev_rows[evs].ravel()].any(), "a scored slate before its cutoff"
    return evs


def project(Q, obs, name, cut):
    """mg_l14_sph's end projection: centre on the observed rows, top-SPH principal axes, unit norm; others zero."""
    Q = np.asarray(Q, np.float64)
    mu = Q[obs].mean(0); Qc = Q[obs] - mu
    _, sv, Vt = np.linalg.svd(Qc, full_matrices=False)
    Q8 = np.zeros((NI, SPH)); Q8[obs] = Qc @ Vt[:SPH].T
    nr = np.linalg.norm(Q8[obs], axis=1); bad = nr < 1e-9
    if bad.any():
        tmp = Q8[obs]; tmp[bad] = 0; tmp[bad, 0] = 1; Q8[obs] = tmp; nr[bad] = 1
    Q8[obs] /= nr[:, None]
    log(f"  project {name} cut {cut}: observed {int(obs.sum())}, singular values {np.round(sv[:12], 2).tolist()}, kept "
        f"{SPH} ({(sv[:SPH] ** 2).sum() / (sv ** 2).sum():.3f} of the variance), degenerate rows {int(bad.sum())}")
    return Q8


def check_unit(Q, where):
    nr = np.linalg.norm(Q, axis=1); nz = nr > 0.5
    assert np.abs(nr[nz] - 1).max() < 1e-4 and (nr[~nz] == 0).all(), f"rows not unit / zero ({where})"
    return nz


# ====================================================================== STEP=qfit
if STEP == "qfit":
    MEM = E("MEM"); assert MEM in MEM_ENV, MEM
    M = import_member(MEM)
    nEt, nRt = len(M.e_user), len(M.r_ev)
    if QMODE == "final":
        append_eval(M)
    log(f"L23 qfit MEM {MEM} QMODE {QMODE} DAYS {DAYS} SMOKE {SMOKE} env {MEM_ENV[MEM][1]} L12REP {L12REP}")
    for d in DAYS:
        cut = cut_of(d); evs = scored_events(M, d, nEt); t1 = time.time()
        pre_row = (M.e_ts < cut)[M.r_ev]
        assert not pre_row[nRt:].any(), "eval rows inside a fit"
        if MEM == "l14":
            F = M.fit(cut, evs); assert F["cut"] == cut
            Q8 = np.asarray(F["Q"], np.float64); obs = check_unit(Q8, f"l14 cut {cut}")
            del F
        elif MEM == "l8":
            F = M.fit(cut); assert F["cut"] == cut
            cn = F["cnt"]; obs = (cn["i_win"] + cn["i_los"] + cn["i_hist"]) > 0
            Q8 = project(F["Q"], obs, "l8", cut); del F
        else:
            R = None; cdir = E("L12_CACHE_DIR", "")
            if cdir and not SMOKE:
                p = f"{cdir}/c{cut}_{str(M.TAG).replace('_lib', '_head' if QMODE == 'val' else '_final')}.npz"
                if os.path.exists(p):
                    R = dict(np.load(p)); log(f"  L12 fit at {cut} reused from the lineage cache {p}")
                else:
                    log(f"  L12 lineage cache {p} not found: fitting")
            if R is None:
                M.CACHE = 0
                c_, R = M.fit((cut, evs)); assert c_ == cut
            assert R["ls"].shape == (NI, M.K) and R["lr"].shape == (NI, M.K)
            clk = np.bincount(R["Ic"].astype(np.int64), weights=R["Yc"].astype(np.float64), minlength=NI)
            obs = clk > 0
            ls = R["ls"].astype(np.float64)
            V = np.log(ls + 1e-6) if L12REP == "ls" else np.log(ls / R["lr"].astype(np.float64))
            Q8 = project(V, obs, f"l12 ({L12REP})", cut); del R
        check_unit(Q8, f"{MEM} cut {cut}")
        np.save(pfile(MEM, cut), Q8.astype(np.float32))
        log(f"QFIT {MEM} {QMODE} day {d} cut {cut}: items {int(obs.sum())}, {time.time() - t1:.0f}s -> {pfile(MEM, cut)}")
    log(f"QFIT_OK {MEM} {QMODE} days {DAYS}")


# ====================================================================== STEP=qavg
def align(Qm, Qa):
    om, oa = np.linalg.norm(Qm, axis=1) > 0.5, np.linalg.norm(Qa, axis=1) > 0.5
    o = om & oa
    assert o.sum() >= 100, "too few shared items"
    c0 = float((Qm[o] * Qa[o]).sum(1).mean())
    U, _, Vt = np.linalg.svd(Qm[o].T @ Qa[o]); Rm = U @ Vt
    Qal = Qm @ Rm
    c1 = float((Qal[o] * Qa[o]).sum(1).mean())
    return Qal, dict(cos_before=c0, cos=c1, shared=int(o.sum()), n_m=int(om.sum()), n_a=int(oa.sum()),
                     det=float(np.linalg.det(Rm)), med=float(np.median((Qal[o] * Qa[o]).sum(1))))


def average(Qal, w, anchor):
    S = np.zeros((NI, SPH)); cov = np.zeros(NI, bool)
    for m, wm in w.items():
        S += wm * Qal[m]; cov |= np.linalg.norm(Qal[m], axis=1) > 0.5
    nr = np.linalg.norm(S, axis=1)
    cancel = cov & (nr < 1e-3)
    aobs = np.linalg.norm(anchor, axis=1) > 0.5
    S[cancel & aobs] = anchor[cancel & aobs]
    for m in w:                                      # cancel without the anchor: first member observing it
        r = cancel & ~aobs & (np.linalg.norm(S, axis=1) < 1e-3) & (np.linalg.norm(Qal[m], axis=1) > 0.5)
        S[r] = Qal[m][r]
    nr = np.linalg.norm(S, axis=1); ok = nr > 1e-9
    S[ok] /= nr[ok][:, None]; S[~ok] = 0
    check_unit(S, "average")
    return S, int(cancel.sum())


if STEP == "qavg":
    days = DAYS                                      # default every day of the mode (subsets: smoke only)
    assert QMODE == "final" or 4 in days, "the val pre-test needs day 4"
    JS =f"{QDIR}/mg_l23_qavg_val{SFX}.json"
    log(f"L23 qavg QMODE {QMODE} days {days} MEMBERS {MEMBERS} QRULE {QRULE} QMIN {QMIN} CMIN {CMIN} CMAX {CMAX} SMOKE {SMOKE}")
    P = {}; AL = {}
    for d in days:
        cut = cut_of(d)
        for m in MEMBERS:
            p = pfile(m, cut); assert os.path.exists(p), f"missing {p} (run STEP=qfit MEM={m} QMODE={QMODE})"
            Q = np.load(p).astype(np.float64); assert Q.shape == (NI, SPH); check_unit(Q, p); P[(m, d)] = Q
        AL[(MEMBERS[0], d)] = P[(MEMBERS[0], d)]
        for m in MEMBERS[1:]:
            Qal, st = align(P[(m, d)], P[("l14", d)]); AL[(m, d)] = Qal; P[(m, d)] = None
            log(f"ALIGN {QMODE} day {d} {m}->l14: alignment cos {st['cos']:.4f} (median {st['med']:.4f}, before "
                f"{st['cos_before']:.4f}), shared items {st['shared']} (member {st['n_m']}, anchor {st['n_a']}), det {st['det']:+.0f}"
                + ("  [> CMAX: redundant]" if st["cos"] > CMAX else "") + ("  [< CMIN: noise]" if st["cos"] < CMIN else ""))
            if d == 4:
                AL[("stat", m)] = st
    for d in days:                                   # member-alone files (aligned; alignment is irrelevant alone)
        for m in MEMBERS:
            np.save(qfile_tmpl(m).format(c=cut_of(d)), AL[(m, d)].astype(np.float32))

    def write_arm(arm, w):
        nc = []
        for d in days:
            S, ncan = average({m: AL[(m, d)] for m in w}, w, AL[("l14", d)]); nc.append(ncan)
            np.save(qfile_tmpl(arm).format(c=cut_of(d)), S.astype(np.float32))
        log(f"ARM {arm} {QMODE}: weights {({m: round(v, 4) for m, v in w.items()})}, cancelled rows per day {nc} -> "
            f"{qfile_tmpl(arm)}")

    if QMODE == "val":
        # ---------------- day-4 pre-test through L14's ridge user solve (QLOAD hook, K = 8)
        L = import_member("l14", {"K": "8", "SPH": "8", "QLOAD": qfile_tmpl("l14")})
        assert L.K == 8 and L.QLOAD
        PZ = np.load(E("POOL", "C:/Users/luka/magpie_pool/pool_r6_rg.npz"))
        y = PZ["y_va"].astype(np.int8); ri = PZ["va_rowidx"].astype(np.int64)
        rk = lambda v: rankdata(v) / len(v)
        BW = {'tsfx24g': 1, 'mnlx_lsf_k24_seed0': 4, 'mnlx_tsf_k16_seed0': 5, 'mnlx_tsf_k20_seed0': 3, 'mnlx_warm_k12_seed0': 2,
              'tsfxw14g': 1, 'tsfx20g': 2, 'tsfx16g': 8, 'lsfx24g': 6, 'rglgb': 16}
        blend = rk(sum(BW[n] * rk(PZ[f"va_{n}"]) for n in BW)); rg = PZ["va_rglgb"]
        assert len(ri) == 479090 and len(y) == len(ri)
        pev = L.r_ev[ri[::10]]
        assert (L.r_ev[ri].reshape(-1, 10) == pev[:, None]).all() and (L.r_click[ri] == y).all() and L.e_ts[pev].min() >= C4
        if SMOKE:
            pev = np.sort(np.random.default_rng(99).choice(pev, SMOKE_N, replace=False))
        l14raw = None; lp = E("L14RAW", f"{D}/mg_l14_b0_rawcos_va.npy")
        if os.path.exists(lp):
            l14raw = np.load(lp).astype(np.float64); assert l14raw.shape == (479090,); log(f"L14RAW {lp} (pool order)")
        else:
            log(f"L14RAW {lp} not found: no rho vs mg_l14_b0 raw")

        def within_spearman(a, b):
            Ar = rankdata(a.reshape(-1, 10), axis=1); Br = rankdata(b.reshape(-1, 10), axis=1)
            Ar -= Ar.mean(1, keepdims=True); Br -= Br.mean(1, keepdims=True)
            den = np.sqrt((Ar * Ar).sum(1) * (Br * Br).sum(1)); ok = den > 0
            return float(((Ar * Br).sum(1)[ok] / den[ok]).mean())

        def within_auc(s, yy):
            S = s.reshape(-1, 10); Y = yy.reshape(-1, 10); has = Y.sum(1) == 1
            S, Y = S[has], Y[has]; pos = (S * Y).sum(1, keepdims=True)
            return float(((S < pos).sum(1) + 0.5 * ((S == pos).sum(1) - 1)).mean() / 9)

        def raw_cos(tmpl):
            L.QLOAD = tmpl
            F = L.fit(C4, pev); X, names, rows = L.event_features(F, pev, raw_only=True); del F
            pos = np.full(len(L.r_ev), -1, np.int64); pos[rows] = np.arange(len(rows))
            j = pos[ri]; out = np.full(len(ri), np.nan); ok = j >= 0
            out[ok] = X[j[ok], names.index("cosf")]
            assert SMOKE or ok.all()
            return out

        PT = {}; anchor_raw = None

        def pretest(name, tmpl):
            global anchor_raw
            s = raw_cos(tmpl); m = np.isfinite(s); ss, yy = s[m], y[m]
            r = dict(auc=float(roc_auc_score(yy, ss)), within=within_auc(ss, yy), rho_blend=within_spearman(ss, blend[m]),
                     rho_rglgb=within_spearman(ss, rg[m]))
            if l14raw is not None:
                r["rho_b0raw"] = within_spearman(ss, l14raw[m])
            if anchor_raw is None:
                anchor_raw = s
            r["rho_anchor"] = within_spearman(ss, anchor_raw[m])
            PT[name] = r
            log(f"PRETEST {name:5s} raw cosf AUC {r['auc']:.5f} within-AUC {r['within']:.4f} | rho blend {r['rho_blend']:.4f} "
                f"rglgb {r['rho_rglgb']:.4f}" + (f" b0raw {r['rho_b0raw']:.4f}" if "rho_b0raw" in r else "")
                + f" anchor {r['rho_anchor']:.4f}" + (f" (rows {int(m.sum())})" if not m.all() else ""))
            return r

        for m in MEMBERS:
            pretest(m, qfile_tmpl(m))
        enter = ["l14"]
        for m in MEMBERS[1:]:
            st = AL[("stat", m)]; ok = PT[m]["within"] >= QMIN and CMIN <= st["cos"] <= CMAX
            log(f"RULE {m}: within-AUC {PT[m]['within']:.4f} (>= {QMIN}), alignment cos {st['cos']:.4f} (in [{CMIN}, {CMAX}]) "
                f"-> {'ENTERS' if ok or not QRULE else 'DROPPED'}" + (" (QRULE=0: forced in)" if (not ok and not QRULE) else ""))
            if ok or not QRULE:
                enter.append(m)
        wauc = {m: max(PT[m]["within"] - 0.75, 1e-3) for m in enter}
        arms = {"w1": {m: 1.0 for m in enter}, "w2": dict(wauc),
                "w1x": {m: 1.0 for m in enter if m != "l12"}, "w2x": {m: wauc[m] for m in enter if m != "l12"}}
        info = {}
        for arm, w in arms.items():
            same = [a for a in arms if a < arm and arms[a] == w]
            info[arm] = dict(weights=w, anchor_only=list(w) == ["l14"], same_as=same[0] if same else None)
            write_arm(arm, w)
            if info[arm]["anchor_only"]:
                log(f"ARM {arm}: anchor only (= mg_l14_b0's items): no head needed"); continue
            if same:
                log(f"ARM {arm}: same members and weights as {same[0]}: no separate head needed"); continue
            pretest(arm, qfile_tmpl(arm))
        best_m = max(MEMBERS, key=lambda m: PT[m]["within"])
        for arm in arms:
            if arm in PT:
                log(f"AVG_VS_BEST {arm}: raw within-AUC {PT[arm]['within']:.4f} vs best member {best_m} "
                    f"{PT[best_m]['within']:.4f} ({PT[arm]['within'] - PT[best_m]['within']:+.4f}); vs anchor l14 "
                    f"{PT['l14']['within']:.4f} ({PT[arm]['within'] - PT['l14']['within']:+.4f})")
        heads = [a for a in arms if a in PT] + [m for m in MEMBERS[1:]]
        json.dump(dict(members=MEMBERS, enter=enter, arms=info, pretest=PT, heads=heads, l12rep=L12REP,
                       align_day4={m: AL[("stat", m)] for m in MEMBERS[1:]}, rule=dict(QMIN=QMIN, CMIN=CMIN, CMAX=CMAX,
                       QRULE=QRULE)), open(JS, "w"), indent=1)
        log(f"QAVG_OK val: heads to run {heads} (QLOAD={qfile_tmpl('<arm>')}); {JS}")
    else:
        assert os.path.exists(JS), f"{JS} missing: run STEP=qavg QMODE=val first"
        J = json.load(open(JS)); assert J["members"] == MEMBERS, (J["members"], MEMBERS)
        want = [a for a in E("ARMS", ",".join(J["arms"])).split(",") if a]
        for arm in want:
            if arm in MEMBERS:
                log(f"ARM {arm} final: member alone (written above)"); continue
            assert arm in J["arms"], arm
            write_arm(arm, {m: float(v) for m, v in J["arms"][arm]["weights"].items()})
        log(f"QAVG_OK final: arms {want} (QLOAD={qfile_tmpl('<arm>')})")
