#!/usr/bin/env python3
"""L17: price the bar for the magpie basin. Held-out house-gate delta of SYNTHETIC candidates as a function of
(standalone AUC, within-event Spearman vs the blend), next to the binormal prediction, plus a two-sibling table.

Run from the BOX repo root (reads adx/pool_rg/, box/kept.json, data/train.npz like box/gate.py; edits nothing):

  python tools/loop/mg_price_bar.py [--l1 data/mg_l1b_va.npy] [--l1-rows ROWS] [--reps 10] [--jobs 48]
         [--auc 0.796,0.800,0.804,0.808,0.812] [--rho 0.85,0.88,0.91,0.94] [--modes A,B]
         [--sib-auc 0.800,0.804,0.808] [--sib-rho 0.88,0.91] [--sib-mutual 0.90] [--out box/mg_price_bar.tsv] [--smoke]

Evaluation only: val labels in event halves (as the house gate), no model fitting, no eval rows or eval files read.

Construction (all on the pool's 479,090 VAL_DAY=4 rows, rows grouped by event of 10, asserted):
  zb = probit(rank) of the fixed-weight base blend (r6_rg pool weights + box/kept.json, as box/gate.py's base);
  zl = probit(rank) of the L1 head (mg_l1b); ranks global over the pool rows, probit(r / (n + 1)).
  signal(t) = (1 - t) zb + t zl, t in [0, 1]          (b = t / (1 - t) in the form zb + b zl + g noise)
  cand      = (1 - u) signal(t) + u e,  u in [0, 1)   (g = u / ((1 - u)(1 - t)))
  Mode A (event-level noise): e = one N(0,1) per event, repeated over its 10 rows. It does not change any within-event
         order, so the within-event Spearman vs the blend is set by t alone (bisection on t), and u only lowers the
         standalone AUC (bisection on u). Within-event structure = blend + pure L1 signal: the KIND case.
  Mode B (within-event noise): e = N(0,1) per row, centred inside each event, scaled to unit variance (event means
         untouched). For each t the within rho is hit by bisection on u; the standalone AUC along that curve is
         scanned over a t grid and the crossing with the LARGEST t (most L1 signal, least noise) is refined by
         bisection. Deviations from the blend = L1 signal + within-event noise: the HARSH case.
  Cells a mode cannot reach are printed as n/a with the reachable range (e.g. A cannot go below L1's own rho).
  Noise draws are fixed (--noise-seed), shared across cells (common random numbers).
  Siblings (mode B solution of the cell): c_k = (1 - u) signal(t) + u (sqrt(1 - s) e_shared + sqrt(s) e_k), k = 1, 2,
         s by bisection so the within-event Spearman between c_1 and c_2 = --sib-mutual. Each sibling keeps the
         cell's construction marginally (different noise draw, achieved values printed).
Gate (house rule as box/gate.py): base = pool + kept columns (rank-normalised); Caruana 48 steps, ties to the first
column, refit on the train half of random event halves, scored on the other half; base + cand vs base. Halves drawn
from default_rng(--seed) sequentially, so reps 0-1 are exactly box/gate.py's 2x2 folds ("house"); --reps more give
the SE (across reps). Siblings: base + c1 + c2 vs base, vs the better single sibling (paired per fold).
Binormal: equal-variance binormal on global probit ranks (docs/R5_LOOP/diag/r15_binorm.py), generalised to k scores:
  AUC* = Phi(sqrt(d' R^-1 d / 2)), d_i = sqrt(2) Phi^-1(AUC_i), R = within-class correlation (mean over the 2 classes);
  printed gain = AUC*(base blend, cand[, cand2]) - AUC(base blend), and x --calib (0.93, the rglgb calibration).
Outputs: tables on stdout, --out TSV (one row per synthetic / real candidate and sibling pair).
CPU-parallel (fork pool, 1 BLAS thread each). --smoke: 20,000 events, 2x2 cells, 1 sibling cell, 1 rep, 8 steps.
"""
import os

for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_k, "1")

import argparse
import json
import math
import multiprocessing as mp
import re
import time

import numpy as np
import pandas as pd
from scipy.stats import norm, rankdata

ap = argparse.ArgumentParser()
ap.add_argument("--pool", default="adx/pool_rg/pool_r6_rg.npz")
ap.add_argument("--pool-json", help="default: --pool with .json")
ap.add_argument("--kept", default="box/kept.json")
ap.add_argument("--no-kept", action="store_true")
ap.add_argument("--train", default="data/train.npz")
ap.add_argument("--l1", default="data/mg_l1b_va.npy", help="L1 val scores (direction of the synthetic signal)")
ap.add_argument("--l1-rows", help="row file of --l1 (default: <dir>/mg_l1b_Rva.npy, <dir>/mg_l1_Rva.npy, data/s4_Rva.npy)")
ap.add_argument("--auc", default="0.796,0.800,0.804,0.808,0.812")
ap.add_argument("--rho", default="0.85,0.88,0.91,0.94")
ap.add_argument("--modes", default="A,B")
ap.add_argument("--sib-auc", default="0.800,0.804,0.808")
ap.add_argument("--sib-rho", default="0.88,0.91")
ap.add_argument("--sib-mutual", default="0.90", help="within-event Spearman between the two siblings (list allowed)")
ap.add_argument("--target-delta", type=float, default=3e-4, help="report the AUC needed for this held-out delta")
ap.add_argument("--calib", type=float, default=0.93, help="binormal calibration factor (actual/pred on rglgb)")
ap.add_argument("--reps", type=int, default=10)
ap.add_argument("--steps", type=int, default=48)
ap.add_argument("--iters", type=int, default=22, help="bisection iterations")
ap.add_argument("--tgrid", type=int, default=21, help="t grid points for the mode-B scan")
ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--noise-seed", type=int, default=1)
ap.add_argument("--max-events", type=int, default=0, help="random subset of events (0 = all)")
ap.add_argument("--jobs", type=int, default=os.cpu_count() or 1)
ap.add_argument("--out", default="box/mg_price_bar.tsv")
ap.add_argument("--smoke", action="store_true")
A = ap.parse_args()
if A.smoke:
    A.reps, A.steps, A.iters, A.tgrid = 1, 8, 12, 7
    A.auc, A.rho, A.sib_auc, A.sib_rho = "0.800,0.808", "0.88,0.94", "0.804", "0.91"
    A.max_events = A.max_events or 20000
    A.out = re.sub(r"(\.tsv)?$", "_smoke.tsv", A.out, count=1)
fl = lambda s: [float(x) for x in s.split(",") if x.strip()]
AUCS, RHOS, SAUC, SRHO, SMUT = fl(A.auc), fl(A.rho), fl(A.sib_auc), fl(A.sib_rho), fl(A.sib_mutual)
MODES = [m.strip().upper() for m in A.modes.split(",") if m.strip()]
assert set(MODES) <= {"A", "B"} and A.reps >= 1
nrm = lambda x: rankdata(x) / len(x)
zp = lambda x: norm.ppf(rankdata(x) / (len(x) + 1))
T0 = time.time()

# ---------------------------------------------------------------- base: pool + kept (as box/gate.py)
Z = np.load(A.pool)
W = json.load(open(A.pool_json or re.sub(r"\.npz$", ".json", A.pool)))["weights"]
Y0 = Z["y_va"].astype(bool); vri = Z["va_rowidx"]; N0 = len(Y0)
assert N0 % 10 == 0, "pool val rows are not a multiple of 10"
ev_of = np.load(A.train)["r_ev"][vri]
assert (ev_of.reshape(-1, 10) == ev_of.reshape(-1, 10)[:, :1]).all(), "pool val rows are not in events of 10"
kept = [] if A.no_kept or not os.path.exists(A.kept) else json.load(open(A.kept))


def align(path, rows):
    v = np.load(path).ravel(); r = np.load(rows).ravel()
    assert len(v) == len(r), f"{path}: {len(v)} scores vs {len(r)} rows in {rows}"
    assert pd.Index(r).is_unique, f"duplicate row indices in {rows}"
    pos = pd.Series(np.arange(len(r)), index=r).reindex(vri).values
    assert not np.isnan(pos).any(), f"{path} misses {int(np.isnan(pos).sum())} pool val rows"
    v = v[pos.astype(np.int64)].astype(np.float64)
    assert np.isfinite(v).all() and np.ptp(v) > 0, f"{path}: non-finite or constant val scores"
    return v


base_names, base_raw, base_w = [], [], []
for k, w in W.items():
    base_names.append(k); base_raw.append(np.asarray(Z[f"va_{k}"], np.float64)); base_w.append(float(w))
for f in kept:
    base_names.append(f["name"]); base_raw.append(align(f["val"], f["val_rows"])); base_w.append(float(f["w"]))

l1_rows = A.l1_rows
if not l1_rows:
    d = os.path.dirname(A.l1) or "."
    for c in (os.path.join(d, "mg_l1b_Rva.npy"), os.path.join(d, "mg_l1_Rva.npy"), "data/s4_Rva.npy"):
        if os.path.exists(c):
            l1_rows = c; break
assert l1_rows, "no row file for --l1 (give --l1-rows)"
l1_raw = align(A.l1, l1_rows)
L1_IN_BASE = any(os.path.realpath(f["val"]) == os.path.realpath(A.l1) for f in kept)

# optional event subset (smoke); whole events, order kept
NE0 = N0 // 10
if A.max_events and A.max_events < NE0:
    sel = np.sort(np.random.default_rng([A.seed, 99]).choice(NE0, A.max_events, replace=False))
    ROWS = (sel[:, None] * 10 + np.arange(10)).ravel()
else:
    ROWS = np.arange(N0)
Y = Y0[ROWS]; N = len(Y); NE = N // 10
base_cols = [nrm(c[ROWS]) for c in base_raw]
NB = len(base_cols)
blend = sum(c * w for c, w in zip(base_cols, base_w)) / sum(base_w)
ZB = zp(blend); ZL = zp(l1_raw[ROWS])


def auc(s, yb=None):
    yb = Y if yb is None else yb
    n1 = int(yb.sum()); n0 = len(yb) - n1
    return float((rankdata(s)[yb].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def _wr(a):  # centred within-event ranks (double argsort: ties broken by order; continuous synthetic scores)
    return a.reshape(-1, 10).argsort(1, kind="stable").argsort(1, kind="stable").astype(np.float64) - 4.5


def wrho(a, b):
    Ra, Rb = _wr(a), _wr(b)
    den = np.sqrt((Ra * Ra).sum(1) * (Rb * Rb).sum(1)); ok = den > 0
    return float(((Ra * Rb).sum(1)[ok] / den[ok]).mean())


RBL = rankdata(blend.reshape(-1, 10), axis=1); RBL -= RBL.mean(1, keepdims=True); RBL_SS = (RBL * RBL).sum(1)  # exact ties


def wrho_b(a):  # within-event Spearman vs the base blend (fast path)
    Ra = _wr(a); den = np.sqrt((Ra * Ra).sum(1) * RBL_SS); ok = den > 0
    return float(((Ra * RBL).sum(1)[ok] / den[ok]).mean())


def wnoise(k):  # within-event noise: centred in each event, unit variance
    e = np.random.default_rng([A.noise_seed, k]).standard_normal((NE, 10))
    e -= e.mean(1, keepdims=True); e *= math.sqrt(10 / 9); return e.ravel()


def enoise(k):  # event-level noise: one draw per event
    return np.repeat(np.random.default_rng([A.noise_seed, k]).standard_normal(NE), 10)


EE, EW, ESH, E1, E2 = enoise(1), wnoise(2), wnoise(3), wnoise(4), wnoise(5)
sig = lambda t: (1 - t) * ZB + t * ZL
cand = lambda t, u, e: (1 - u) * sig(t) + u * e
BASE_AUC = auc(blend); L1_AUC = auc(ZL); RHO_L1 = wrho_b(ZL)
UMAX = 0.995


def bisect(f, target, lo, hi, iters, flo=None, fhi=None):
    """x in [lo, hi] with f(x) = target for f monotone (either direction); None if target is outside [f(lo), f(hi)]."""
    flo = f(lo) if flo is None else flo; fhi = f(hi) if fhi is None else fhi
    if not (min(flo, fhi) <= target <= max(flo, fhi)):
        return None
    dec = flo > fhi
    for _ in range(iters):
        m = 0.5 * (lo + hi)
        if (f(m) > target) == dec:
            lo = m
        else:
            hi = m
    return 0.5 * (lo + hi)


# ---------------------------------------------------------------- solvers (pool tasks)
def solve_A(rho):
    t = bisect(lambda t: wrho_b(sig(t)), rho, 0.0, 1.0, A.iters)
    if t is None:
        return [(a, None, None, f"rho {rho:.3f} outside [{RHO_L1:.3f} (L1), 1]") for a in AUCS]
    amax = auc(sig(t)); out = []
    for a in AUCS:
        u = bisect(lambda u: auc(cand(t, u, EE)), a, 0.0, UMAX, A.iters, flo=amax)
        out.append((a, t, u, "" if u is not None else f"max AUC at this rho {amax:.5f}"))
    return out


def fB(t, rho):
    u = bisect(lambda u: wrho_b(cand(t, u, EW)), rho, 0.0, UMAX, A.iters)
    return (None, None) if u is None else (u, auc(cand(t, u, EW)))


def scan_B(rho):
    ts = list(np.linspace(0.0, 1.0, A.tgrid))
    t0 = bisect(lambda t: wrho_b(sig(t)), rho, 0.0, 1.0, A.iters)  # largest t that needs no noise
    if t0 is not None:
        ts = [t for t in ts if t < t0] + [t0]
    return rho, [(t,) + fB(t, rho) for t in ts]


def refine_B(task):
    rho, a, scan = task
    pts = [(t, f) for t, u, f in scan if f is not None]
    if not pts:
        return rho, a, None, None, "no feasible t"
    br = None
    for (t1, f1), (t2, f2) in reversed(list(zip(pts[:-1], pts[1:]))):
        if (f1 - a) * (f2 - a) <= 0:
            br = (t1, f1, t2, f2); break
    if br is None:
        fs = [f for _, f in pts]
        return rho, a, None, None, f"AUC range at this rho {min(fs):.5f}-{max(fs):.5f}"
    lo, f_lo, hi, f_hi = br; inc = f_hi > f_lo
    for _ in range(A.iters):
        m = 0.5 * (lo + hi); u, f = fB(m, rho)
        if f is None:
            hi = m; continue
        if (f < a) == inc:
            lo = m
        else:
            hi = m
    for t in (0.5 * (lo + hi), lo, hi):
        u, f = fB(t, rho)
        if u is not None:
            return rho, a, t, u, ""
    return rho, a, None, None, "refine failed"


def sib_noise(s, ek):
    return math.sqrt(1 - s) * ESH + math.sqrt(s) * ek


def solve_sib(task):
    a, rho, m, t, u = task
    mut = lambda s: wrho(cand(t, u, sib_noise(s, E1)), cand(t, u, sib_noise(s, E2)))
    m1 = mut(1.0)
    s = bisect(mut, m, 0.0, 1.0, A.iters, flo=1.0, fhi=m1)
    note = ""
    if s is None:
        s = 1.0; note = f"independent noise gives mutual {m1:.3f} > target"
    return a, rho, m, t, u, s, note


# ---------------------------------------------------------------- gate (house rule, as box/gate.py / mg_gate_nested.py)
X = None
HALVES = None


def caruana(Xs, yb, steps):
    """box/gate.py's Caruana: each step adds the column maximising the AUC of the running mean (first on ties)."""
    n, m = Xs.shape; n1 = int(yb.sum()); n0 = n - n1; c0 = n1 * (n1 + 1) / 2
    cnt = np.zeros(m, np.int64); acc = np.zeros(n)
    for _ in range(steps):
        R = rankdata(acc[:, None] + Xs, axis=0)
        a = (R[yb].sum(0) - c0) / (n1 * n0)
        j = int(np.argmax(a)); cnt[j] += 1; acc += Xs[:, j]
    return cnt


def work(task):
    cols, r, h = task
    tr = HALVES[r] if h == 0 else ~HALVES[r]
    itr = np.flatnonzero(np.repeat(tr, 10)); ite = np.flatnonzero(np.repeat(~tr, 10)); c = list(cols)
    cnt = caruana(X[np.ix_(itr, c)], Y[itr], A.steps)
    s = X[np.ix_(ite, c)].astype(np.float64) @ cnt.astype(np.float64)
    return task, cnt, auc(s, Y[ite])


def binorm_gain(zs):
    """equal-variance binormal AUC of the optimal linear mix of [blend] + zs, minus the blend's AUC."""
    zz = [ZB] + list(zs)
    aucs = np.array([BASE_AUC] + [auc(z) for z in zs])
    R = np.mean([np.corrcoef(np.vstack([z[Y == c] for z in zz])) for c in (False, True)], axis=0)
    d = math.sqrt(2) * norm.ppf(aucs)
    q = float(d @ np.linalg.solve(R, d))
    return float(norm.cdf(math.sqrt(max(q, 0) / 2)) - BASE_AUC), float(R[0, 1:].mean())


def se_rep(Dm):
    m = np.asarray(Dm, float).mean(1)
    return float(m.std(ddof=1) / math.sqrt(len(m))) if len(m) > 1 else float("nan")


def pmap(fn, items, pool):
    return list(pool.imap(fn, items, chunksize=1)) if pool else list(map(fn, items))


if __name__ == "__main__":
    print(f"L17 price-the-bar | base: pool {list(W)} + kept {[f['name'] for f in kept]} ({NB} columns) | "
          f"{N:,} rows / {NE:,} events{' (SUBSET)' if N < N0 else ''}", flush=True)
    print(f"base blend AUC {BASE_AUC:.5f} | L1 {A.l1} (rows {l1_rows}): AUC {L1_AUC:.5f}, within rho vs blend "
          f"{RHO_L1:.3f}{' | L1 IS IN THE BASE (kept): prices a family beyond L1' if L1_IN_BASE else ''}", flush=True)
    print("CAVEAT: synthetic errors are blend + L1 signal + Gaussian noise, not a real family's structured errors. Mode A "
          "(event noise) is the kind case, mode B (within-event noise) the harsh one; the binormal column and the two "
          "real points (0.796 @ rho 0.85 -> +0.00006, mg_l1b; 0.8115 @ rho 0.906 -> +0.0014, rglgb) are the calibration.",
          flush=True)
    pool = mp.get_context("fork").Pool(A.jobs) if A.jobs > 1 else None

    # ---- solve the cells
    sol = {}  # (mode, auc, rho) -> (t, u, note)
    if "A" in MODES:
        for rho, res in zip(RHOS, pmap(solve_A, RHOS, pool)):
            for a, t, u, note in res:
                sol[("A", a, rho)] = (t, u, note)
    b_cells = sorted(set(([(a, r) for a in AUCS for r in RHOS] if "B" in MODES else []) + [(a, r) for a in SAUC for r in SRHO]))
    b_rhos = sorted({r for _, r in b_cells})
    scans = dict(pmap(scan_B, b_rhos, pool)) if b_rhos else {}
    for rho, a, t, u, note in pmap(refine_B, [(r, a, scans[r]) for a, r in b_cells], pool):
        sol[("B", a, rho)] = (t, u, note)
    print(f"cells solved ({(time.time() - T0) / 60:.1f} min)", flush=True)

    # ---- candidates
    C = []  # dicts: kind, auc_t, rho_t, t, u, col (raw), ...
    for (mode, a, rho), (t, u, note) in sorted(sol.items()):
        if mode == "B" and "B" not in MODES:
            continue  # solved only for the siblings
        rec = dict(kind=mode, auc_t=a, rho_t=rho, t=t, u=u, note=note)
        if t is not None and u is not None:   # unreachable cells (u None) are reported n/a, never built
            rec["col"] = cand(t, u, EE if mode == "A" else EW)
        C.append(rec)
    if not L1_IN_BASE:
        C.append(dict(kind="real", auc_t=np.nan, rho_t=np.nan, t=1.0, u=0.0, note="mg_l1b itself", col=ZL.copy()))
    sib_tasks = []
    for a in SAUC:
        for rho in SRHO:
            t, u, note = sol[("B", a, rho)]
            for m in SMUT:
                if t is None or u is None:
                    print(f"  [sib n/a] auc {a} rho {rho}: {note}", flush=True)
                else:
                    sib_tasks.append((a, rho, m, t, u))
    SIB = []
    for a, rho, m, t, u, s, note in pmap(solve_sib, sib_tasks, pool):
        j1 = len(C); C.append(dict(kind="sib1", auc_t=a, rho_t=rho, t=t, u=u, s=s, note=note, col=cand(t, u, sib_noise(s, E1))))
        j2 = len(C); C.append(dict(kind="sib2", auc_t=a, rho_t=rho, t=t, u=u, s=s, note=note, col=cand(t, u, sib_noise(s, E2))))
        SIB.append(dict(auc_t=a, rho_t=rho, mut_t=m, s=s, j1=j1, j2=j2, note=note))
    for c in C:
        if "col" in c:
            c["auc"] = auc(c["col"]); c["rho"] = wrho_b(c["col"]); c["z"] = zp(c["col"])
            c["bn"], c["r_cls"] = binorm_gain([c["z"]])
            tt, uu = c["t"], c["u"]
            c["b"] = tt / (1 - tt) if tt < 1 else np.inf
            c["g"] = uu / ((1 - uu) * (1 - tt)) if tt < 1 else np.inf
    for sb in SIB:
        c1, c2 = C[sb["j1"]], C[sb["j2"]]
        sb["mut"] = wrho(c1["col"], c2["col"]); sb["bn_joint"], _ = binorm_gain([c1["z"], c2["z"]])
    live = [j for j, c in enumerate(C) if "col" in c]
    print(f"{len(live)} candidate columns, {len(SIB)} sibling pairs ({(time.time() - T0) / 60:.1f} min)", flush=True)

    # ---- gate
    X = np.column_stack(base_cols + [nrm(C[j]["col"]) if "col" in C[j] else np.zeros(N) for j in range(len(C))]).astype(np.float32)
    rng = np.random.default_rng(A.seed)  # sequential draws: reps 0-1 == box/gate.py's folds
    HALVES = np.array([rng.random(NE) < 0.5 for _ in range(A.reps)])
    if pool:
        pool.close(); pool.join()
        pool = mp.get_context("fork").Pool(A.jobs) if A.jobs > 1 else None  # re-fork so workers see X / HALVES
    B = tuple(range(NB)); CI = lambda j: NB + j
    keys = []
    for r in range(A.reps):
        for h in (0, 1):
            keys.append((B, r, h)); keys += [(B + (CI(j),), r, h) for j in live]
            keys += [(B + (CI(sb["j1"]), CI(sb["j2"])), r, h) for sb in SIB]
    keys = list(dict.fromkeys(keys)); keys.sort(key=lambda k: -len(k[0]))
    CACHE = {}; t1 = time.time(); step = max(1, len(keys) // 20)
    print(f"[gate] {len(keys)} Caruana fits ({A.reps} reps x 2 halves, {A.steps} steps) on {A.jobs} processes", flush=True)
    it = pool.imap_unordered(work, keys, chunksize=1) if pool else map(work, keys)
    for i, (k, cnt, a) in enumerate(it, 1):
        CACHE[k] = (cnt, a)
        if i % step == 0 or i == len(keys):
            el = time.time() - t1
            print(f"  {i}/{len(keys)}  {el / 60:.1f} min, ~{el / i * (len(keys) - i) / 60:.1f} min left", flush=True)
    if pool:
        pool.close(); pool.join()
    AU = lambda cols, r, h: CACHE[(cols, r, h)][1]
    base_o = np.array([[AU(B, r, h) for h in (0, 1)] for r in range(A.reps)])
    hr = min(2, A.reps)
    for j in live:
        cols = B + (CI(j),)
        D = np.array([[AU(cols, r, h) for h in (0, 1)] for r in range(A.reps)]) - base_o
        c = C[j]; c["D"] = D; c["d"] = D.mean(); c["se"] = se_rep(D); c["pos"] = int((D > 0).sum())
        c["house"] = D[:hr].mean(); c["house_k"] = int((D[:hr] > 0).sum())
        c["w48"] = float(np.mean([CACHE[(cols, r, h)][0][-1] for r in range(A.reps) for h in (0, 1)]))
    for sb in SIB:
        cols = B + (CI(sb["j1"]), CI(sb["j2"]))
        DJ = np.array([[AU(cols, r, h) for h in (0, 1)] for r in range(A.reps)]) - base_o
        jb = max((sb["j1"], sb["j2"]), key=lambda j: C[j]["d"])
        sb.update(dj=DJ.mean(), dj_se=se_rep(DJ), d_best=C[jb]["d"], diff=(DJ - C[jb]["D"]).mean(),
                  diff_se=se_rep(DJ - C[jb]["D"]), diff_pos=int((DJ - C[jb]["D"] > 0).sum()),
                  bn_best=max(C[sb["j1"]]["bn"], C[sb["j2"]]["bn"]))

    # ---------------------------------------------------------------- report
    nF = 2 * A.reps
    print(f"\nheld-out house-gate delta (base + cand vs base; mean over {nF} halves, SE across {A.reps} reps; house = "
          f"reps 0-{hr - 1} = box/gate.py folds); bn = binormal gain, bn*{A.calib} calibrated")
    hdr = (f"{'kind':5s} {'aucT':>6s} {'rhoT':>5s} | {'auc':>7s} {'rho':>6s} {'b':>7s} {'g':>7s} | {'delta':>9s} {'SE':>8s} "
           f"{'>0':>6s} {'house':>9s} {'k':>4s} {'w/48':>5s} | {'bn':>9s} {'bn*cal':>9s} {'r_cls':>6s}")
    print(hdr + "\n" + "-" * len(hdr))
    for c in C:
        if c["kind"] in ("sib1", "sib2"):
            continue
        if "col" not in c:
            print(f"{c['kind']:5s} {c['auc_t']:6.3f} {c['rho_t']:5.2f} | n/a: {c['note']}"); continue
        print(f"{c['kind']:5s} {c['auc_t']:6.3f} {c['rho_t']:5.2f} | {c['auc']:7.5f} {c['rho']:6.3f} {c['b']:7.3f} {c['g']:7.3f} | "
              f"{c['d']:+9.5f} {c['se']:8.5f} {c['pos']:>3d}/{nF:<2d} {c['house']:+9.5f} {c['house_k']}/{2 * hr} {c['w48']:5.1f} | "
              f"{c['bn']:+9.5f} {c['bn'] * A.calib:+9.5f} {c['r_cls']:6.3f}")

    for mode in MODES:
        print(f"\nmode {mode}: mean held-out delta (binormal*{A.calib} in brackets); rows = within rho target, cols = AUC target")
        print(f"{'rho':>5s} " + " ".join(f"{a:>21.3f}" for a in AUCS) + f"   AUC for {A.target_delta:+.4f}")
        for rho in RHOS:
            cells, pts = [], []
            for a in AUCS:
                c = next((c for c in C if c["kind"] == mode and c["auc_t"] == a and c["rho_t"] == rho), None)
                if c is None or "col" not in c:
                    cells.append(f"{'n/a':>21s}"); continue
                cells.append(f"{c['d']:+.5f} [{c['bn'] * A.calib:+.5f}]".rjust(21)); pts.append((c["auc"], c["d"]))
            need = "n/a"
            if pts:
                pts.sort()
                if pts[0][1] >= A.target_delta:
                    need = f"<= {pts[0][0]:.4f}"
                elif pts[-1][1] < A.target_delta:
                    need = f"> {pts[-1][0]:.4f}"
                else:
                    for (a1, d1), (a2, d2) in zip(pts[:-1], pts[1:]):
                        if d1 < A.target_delta <= d2:
                            need = f"~{a1 + (A.target_delta - d1) / (d2 - d1) * (a2 - a1):.4f}"; break
            print(f"{rho:5.2f} " + " ".join(cells) + f"   {need}")

    if SIB:
        print(f"\ntwo siblings (mode B, shared L1 signal, partly shared within-event noise): joint = base + c1 + c2 vs base; "
              f"better = the better single sibling; diff = joint - better, paired per fold")
        h2 = (f"{'aucT':>6s} {'rhoT':>5s} {'mutT':>5s} | {'mut':>6s} {'s':>5s} {'auc1':>7s} {'auc2':>7s} | {'joint':>9s} {'SE':>8s} "
              f"{'better':>9s} {'diff':>9s} {'SE':>8s} {'>0':>6s} | {'bn joint':>9s} {'bn best':>9s}  note")
        print(h2 + "\n" + "-" * len(h2))
        for sb in SIB:
            c1, c2 = C[sb["j1"]], C[sb["j2"]]
            print(f"{sb['auc_t']:6.3f} {sb['rho_t']:5.2f} {sb['mut_t']:5.2f} | {sb['mut']:6.3f} {sb['s']:5.3f} {c1['auc']:7.5f} "
                  f"{c2['auc']:7.5f} | {sb['dj']:+9.5f} {sb['dj_se']:8.5f} {sb['d_best']:+9.5f} {sb['diff']:+9.5f} "
                  f"{sb['diff_se']:8.5f} {sb['diff_pos']:>3d}/{nF:<2d} | {sb['bn_joint'] * A.calib:+9.5f} "
                  f"{sb['bn_best'] * A.calib:+9.5f}  {sb['note']}")

    # ---------------------------------------------------------------- TSV
    rows = []
    for c in C:
        rec = {k: c.get(k, np.nan) for k in ("kind", "auc_t", "rho_t", "auc", "rho", "t", "u", "b", "g", "s", "d", "se",
                                             "pos", "house", "house_k", "w48", "bn", "r_cls", "note")}
        rec["n_folds"] = nF; rec["bn_cal"] = rec["bn"] * A.calib if "bn" in c else np.nan
        rows.append(rec)
    for sb in SIB:
        rows.append(dict(kind="pair", auc_t=sb["auc_t"], rho_t=sb["rho_t"], mut_t=sb["mut_t"], mut=sb["mut"], s=sb["s"],
                         d=sb["dj"], se=sb["dj_se"], d_best=sb["d_best"], diff=sb["diff"], diff_se=sb["diff_se"],
                         diff_pos=sb["diff_pos"], n_folds=nF, bn=sb["bn_joint"], bn_cal=sb["bn_joint"] * A.calib,
                         bn_best=sb["bn_best"], note=sb["note"]))
    os.makedirs(os.path.dirname(A.out) or ".", exist_ok=True)
    pd.DataFrame(rows).to_csv(A.out, sep="\t", index=False, float_format="%.6g")
    print(f"\nwrote {A.out} ({(time.time() - T0) / 60:.1f} min total)")
