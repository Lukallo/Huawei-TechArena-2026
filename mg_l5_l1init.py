"""loop-magpie L5 step 1: L1's signed observed-only ALS item factors Q at the cutoffs the production recipe needs.

  K=16 OUT=data_l5q python mg_l5_l1init.py 1 2 3 4 5 6 7     # -> OUT/mg_l5_Q_K16_c{c}.npz (Q, cut, config), c = day d
  SMOKE=1 (SW=2): same code path, few sweeps, for the job's smoke step.

The fit is mg_l1_sals.py fit() (BIAS=0 path) re-stated here so this file is self-contained and needs no pool file:
clicks +1 / skips -A (weight WS) on OBSERVED (user, item) cells only, no implicit zeros, ridge LAM, free users, SVD warm
start of the signed matrix, SW alternating sweeps. Config default = JOB-magpie-1 (K16 INIT=svd WS=0.1 LAM=3 SW=20 A=0.3).

Data per cutoff c (leak rule):
  - labelled train impressions with e_ts < c only (positives = clicks, skips = shown-not-clicked, a pair that is ever a
    positive before c is never a skip);
  - history (click-log) entries with h_ts < c from train.npz AND eval.npz (eval users' pre-cutoff clicks; the production
    pipeline's click log P.L_* is built the same way, from both files). Eval impressions are never read (no labels).
Nothing at or after c is read; asserted below.
"""
import os
import sys
import time

import numpy as np
import scipy.sparse as sp

E = os.environ.get
D = E("DATA_DIR", "data"); OUT = E("OUT", "data_l5q"); T0, DAY = 1737331200, 86400
SMOKE = int(E("SMOKE", 0))
K = int(E("K", 16)); A = float(E("A", 0.3)); LAM = float(E("LAM", 3.0)); WS = float(E("WS", 0.1))
SW = int(E("SW", 2 if SMOKE else 20)); INIT = E("INIT", "svd"); SEED = int(E("SEED", 0))
t0 = time.time()


def log(*a):
    print(*a, f"[{time.time() - t0:.0f}s]", flush=True)


days = [float(x) for x in sys.argv[1:]] or [4.0]
os.makedirs(OUT, exist_ok=True)
z = np.load(f"{D}/train.npz"); ev = np.load(f"{D}/eval.npz")
meta = np.load(f"{D}/meta.npz")
NU, NI = int(meta["n_users"]), int(meta["n_items"])     # same vocab as pipeline.py (L1 hard-codes 54456 / 50000)
r_ev, r_user, r_item, r_click = z["r_ev"], z["r_user"], z["r_item"], z["r_click"]
r_ts = z["e_ts"][r_ev]
hu = np.concatenate([z["e_user"][np.repeat(np.arange(len(z["e_ts"])), np.diff(z["h_off"]))],
                     ev["e_user"][np.repeat(np.arange(len(ev["e_ts"])), np.diff(ev["h_off"]))]]).astype(np.int64)
h_item = np.concatenate([z["h_item"], ev["h_item"]]).astype(np.int64)
h_ts = np.concatenate([z["h_ts"], ev["h_ts"]])
log(f"K {K} A {A} LAM {LAM} WS {WS} SW {SW} INIT {INIT} SMOKE {SMOKE} days {days} -> {OUT}")


def solve(Wm, WTm, F, n):
    Z = (F[:, :, None] * F[:, None, :]).reshape(len(F), -1)
    G = np.asarray(Wm @ Z).reshape(n, F.shape[1], F.shape[1]); b = np.asarray(WTm @ F)
    G[:, np.arange(F.shape[1]), np.arange(F.shape[1])] += LAM
    return np.linalg.solve(G, b[:, :, None])[:, :, 0]


def fit(cut):
    pre = r_ts < cut
    cu, ci, cc = r_user[pre].astype(np.int64), r_item[pre].astype(np.int64), r_click[pre]
    hk = h_ts < cut
    assert (r_ts[pre] < cut).all() and (h_ts[hk] < cut).all()
    pos = np.unique(np.concatenate([hu[hk] * NI + h_item[hk], cu[cc == 1] * NI + ci[cc == 1]]))
    skp = np.unique(cu[cc == 0] * NI + ci[cc == 0]); skp = skp[~np.isin(skp, pos)]
    U = np.concatenate([pos // NI, skp // NI]).astype(np.int32); I = np.concatenate([pos % NI, skp % NI]).astype(np.int32)
    T = np.concatenate([np.ones(len(pos)), -A * np.ones(len(skp))])
    W = np.concatenate([np.ones(len(pos)), WS * np.ones(len(skp))])
    Wu = sp.csr_matrix((W, (U, I)), shape=(NU, NI)); WTu = sp.csr_matrix((W * T, (U, I)), shape=(NU, NI))
    Wi = Wu.T.tocsr(); WTi = WTu.T.tocsr()
    rng = np.random.default_rng(SEED)
    Q = rng.normal(0, 0.1, (NI, K))
    if INIT == "svd":   # as L1: warm start from the truncated SVD of the signed (w*t) matrix
        from scipy.sparse.linalg import svds
        _, sv, vt = svds(WTu.astype(np.float64), k=K, random_state=SEED)
        Q = vt.T * np.sqrt(sv)[None, :] + rng.normal(0, 1e-3, (NI, K))
    for s in range(SW):
        P = solve(Wu, WTu, Q, NU)
        Q = solve(Wi, WTi, P, NI)
    log(f"fit c={cut}: rows<c {pre.sum():,}, hist<c {hk.sum():,}, obs {len(U):,} (pos {len(pos):,}, skip {len(skp):,})")
    return Q.astype(np.float32), len(pos), len(skp)


for d in days:
    c = int(T0 + d * DAY)
    out = f"{OUT}/mg_l5_Q_K{K}_c{c}.npz"
    if os.path.exists(out):
        log(f"exists, skip: {out}"); continue
    Q, npos, nskp = fit(c)
    assert Q.shape == (NI, K) and np.isfinite(Q).all()
    nr = np.linalg.norm(Q, axis=1)
    log(f"  day {d:g}: |Q| rows zero {np.mean(nr < 1e-6):.3f}, norm q10/50/90 {np.quantile(nr, [.1, .5, .9]).round(4)}")
    tmp = out + ".tmp.npz"
    np.savez(tmp, Q=Q, cut=c, K=K, A=A, LAM=LAM, WS=WS, SW=SW, INIT=INIT, SEED=SEED, npos=npos, nskp=nskp)
    os.replace(tmp, out)
    log(f"  wrote {out}")
log("L1INIT done")
