#!/usr/bin/env python3
"""loop-magpie B12 (docs/LOOP_magpie/QUEUE.md B12, PANEL.md B12): the exposure sampler fitted by its own likelihood.

r5b_expo.exposure_feats reads exposure through ONE estimator: a truncated SVD (k 24) of the row/col^0.5-normalised
user x item impression matrix, factor 0 (popularity) dropped. Here the same matrix is fitted as the log-linear sampler
  n_ui ~ Poisson(exp(a_u + b_i + e_u . f_i)),   rank R = k - 1 = 23 (r5b's 23 used factors; b_i takes factor 0's role)
by maximum likelihood over ALL cells (zeros included). a_u is profiled out in closed form (a_u = log n_u - log Z_u,
Z_u = sum_i exp(b_i + e_u.f_i)), which leaves the per-user multinomial / softmax-over-the-catalogue likelihood
  J = sum_u [ n_u logsumexp_i(b_i + e_u.f_i) - sum_i n_ui (b_i + e_u.f_i) + LAMU/2 |e_u|^2 ] + LAMI/2 sum_i |f_i|^2.
The zero cells enter only through the per-user normaliser, computed exactly in user chunks (CH x 50,000 dense logits,
never the full matrix). Alternating fit: E-step = per-user Newton steps (exact per-user Hessian n_u Cov_P(f) + LAMU I,
stored and refreshed every HREF epochs, step halving on any increase of J_u); F/b-step = one Adam sweep over random user
chunks (unbiased chunk gradient). Init: r5b's own SVD basis (factors 1..R, rms row norm INIT_SCALE), b_i = log pop.
After the fit the factors are rotated to the orthogonal basis of E F' ordered by singular value (E F' unchanged).

Features for a scored row (events of 10 rows): e = the Poisson fold-in (MLE of e given F, b; zero init) on that
event's OWN counts = the user's base impressions + the event's own slate, then
  * drop-in (k = 24 only): r5b_expo's exact feature names and formulas with factor slot 0 = 0 (popularity lives in b_i,
    as r5b drops factor 0), slots 1..23 = the rotated Poisson factors, item vectors unit-normalised as in r5b;
    user vector = the fold-in e (UVEC=fold, default) or r5b's profile = mean unit item vector over base + own slate
    (UVEC=prof). Same 38 names -> family.py's expo_{mode}.npz layout unchanged (Q23 columns copied from production).
  * exm (pre-test columns, 7): exm_cos = cos(e, f_i), exm_dot = e.f_i, exm_rate = b_i + e.f_i, exm_cos_rk / _dmax
    (within event), exm_unorm = |e|, exm_nimp = log1p(base impressions of the user).

Leak (asserted): the matrix is EXACTLY r5b_expo's: impressions (label never read) of train rows with event time < the
cutoff c, plus the slate of each user's first scored event (first_event_mask; the eval/pool sets have one event per
user, asserted in the pre-test). Every scored event has e_ts >= c. A row's fold-in uses only base impressions < c and
its own slate (the fit's user vectors, which include a first slate, are never used for features). Labels are read for
log lines and the pre-test metrics only.

Modes (run from a job worktree = claude-dev@<CLAUDE_DEV_COMMIT> + this file; data/*.npz linked; see mg_b12_driver.sh):
  selftest                       synthetic Poisson data: gradient vs autograd, J monotone, recovery, fold-in = fit rows,
                                 rotation identity, drop-in names = r5b names -> SELFTEST_OK (seconds)
  base OUT.npy                   (cwd = box repo root) kept blend val scores (box/gate.py pool + kept) in pool row order
  fitarm NAME K CNT              pre-test fit at C4 on the pool rows (POOL=.../pool_r6_rg.npz): writes
                                 box/work/b12/pre_NAME.npz (exm columns + drop-in ex_cos fold/prof) + pre_NAME.json
  eval BASE.npy                  r5b control (REPRO vs 0.5696), within table, paired bootstrap, residual harness
                                 (box3_resmine calibration + shallow arm 7 leaves / min 2000, rounds RROUNDS) for the
                                 MAIN arm's 7 exm columns and the r5b 7-column control -> VERDICT B12: PASS/PARK/DEAD
  build                          MODE=val|final SRC=<lineage dir with cache rows> PEXPO=<production expo_{mode}.npz>
                                 OUT=<new expo_{mode}.npz>: family.py's blocks (one fit per cutoff day + the test
                                 cutoff), r5b columns replaced by the Poisson drop-in, Q23 columns copied; SMOKE=1 = the
                                 test block only, compared with production, nothing written
  loo BOXROOT SIB OUTDIR         a gate dir whose box/kept.json is BOXROOT's minus SIB (absolute paths; adx, data
                                 linked) for the replacement reading; BOXROOT's kept.json is not touched
  net ARM_GATED CTL_GATED [bar]  paired net of two gate.py outputs (same rng(0) house halves) -> B12 FAMILY VERDICT
Env: NT (threads, 16), K (24), CNT (bin = r5b's unique-pair matrix | raw = impression counts), EPOCHS (25), LR (0.01),
     LAMU (1), LAMI (1), ESTEP (2 Newton steps per epoch), HREF (4: Hessian refresh every HREF epochs), NFOLD (8 fold-in
     Newton steps), CH (2048 users per chunk), INIT_SCALE (1), SEED (0), UVEC (fold|prof), MAIN (k24), RROUNDS
     (250,500), POOL, B12_WD (box/work/b12), SMOKE. Untested on real data (written on the laptop, which runs no compute): selftest + smoke first.
"""
import json
import os
import re
import sys
import time

_E = os.environ.get
NT = int(_E("NT", 16))
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, str(NT))
import numpy as np  # noqa: E402
import scipy.sparse as sp  # noqa: E402

NU, NI = 54456, 50000
T0, DAY = 1737331200, 86400
C4, C7 = T0 + 4 * DAY, T0 + 7 * DAY
F32 = np.float32
BLOCKS = ((1, 5), (5, 9), (9, 13), (13, 17), (17, 24), (1, 17))     # r5b_expo.BLOCKS
SMOKE = int(_E("SMOKE", 0))
CFG = dict(EPOCHS=int(_E("EPOCHS", 1 if SMOKE else 25)), LR=float(_E("LR", 0.01)), LAMU=float(_E("LAMU", 1.0)),
           LAMI=float(_E("LAMI", 1.0)), ESTEP=int(_E("ESTEP", 2)), HREF=int(_E("HREF", 4)),
           NFOLD=int(_E("NFOLD", 2 if SMOKE else 8)), CH=int(_E("CH", 2048)), INIT_SCALE=float(_E("INIT_SCALE", 1.0)),
           SEED=int(_E("SEED", 0)))
UVEC = _E("UVEC", "fold"); assert UVEC in ("fold", "prof"), UVEC
WD = _E("B12_WD", "box/work/b12")              # pre-test files (smoke: its own dir)
t0 = time.time()


def log(*a):
    print(f"[{time.time() - t0:6.0f}s]", *a, flush=True)


def _torch():
    import torch
    torch.set_num_threads(NT)
    return torch


def _t(x):
    torch = _torch()
    return torch.from_numpy(np.ascontiguousarray(x, dtype=F32))


def count_matrix(u, i, nrow, ncol, cnt):
    """user x item impression counts (cnt=raw) or r5b_expo's unique shown pairs (cnt=bin), float32 CSR."""
    assert cnt in ("bin", "raw"), cnt
    M = sp.csr_matrix((np.ones(len(u), F32), (np.asarray(u, np.int64), np.asarray(i, np.int64))), shape=(nrow, ncol))
    M.sum_duplicates()
    if cnt == "bin":
        M.data[:] = 1
    return M


# ------------------------------------------------------------------------------------------------- the Poisson MF
def _obj_grad(e, Sc, cbc, n, F, b, lamu):
    """per-row J_u, dJ_u/de_u, P_u (softmax over the catalogue), P_u F for user vectors e (rows of one chunk)."""
    torch = _torch()
    L = e @ F.T
    L += b
    lse = torch.logsumexp(L, 1)
    L -= lse[:, None]
    L.exp_()                                                          # L is P now
    PF = L @ F
    J = n * lse - cbc - (Sc * e).sum(1) + 0.5 * lamu * (e * e).sum(1)
    G = n[:, None] * PF - Sc + lamu * e
    return J, G, L, PF


def _hess(P, PF, FF, n, lamu, R):
    torch = _torch()
    H = (P @ FF).view(-1, R, R) - PF[:, :, None] * PF[:, None, :]
    return n[:, None, None] * H + lamu * torch.eye(R)


def estep(C, F, b, E0, lamu, iters, ch, refresh_its=(0,), Hstore=None):
    """Newton fold-in of the user vectors for the count rows C (csr, rows x NI) with F, b fixed; rows with no count get
    e = 0. Each row's objective is strictly convex (logsumexp + ridge); a step that raises J_u is halved (per row).
    Returns E, J (per row), |grad| (per row)."""
    torch = _torch()
    nrow, R = C.shape[0], F.shape[1]
    n_all = np.asarray(C.sum(1)).ravel().astype(F32)
    Fn, bn = F.numpy(), b.numpy()
    FF = (F[:, :, None] * F[:, None, :]).reshape(F.shape[0], R * R)
    E = E0.clone(); Jt = torch.zeros(nrow); gn = torch.zeros(nrow)
    E[torch.from_numpy(np.flatnonzero(n_all == 0))] = 0
    rows = np.flatnonzero(n_all > 0)
    assert Hstore is not None or 0 in refresh_its
    for lo in range(0, len(rows), ch):
        r = rows[lo:lo + ch]; rt = torch.from_numpy(r); Cc = C[r]
        Sc = _t(Cc @ Fn); cbc = _t(Cc @ bn); n = _t(n_all[r])
        e = E[rt].clone()
        J, G, P, PF = _obj_grad(e, Sc, cbc, n, F, b, lamu)
        alpha = torch.ones(len(r))
        H = None if Hstore is None else Hstore[rt]
        for it in range(iters):
            if it in refresh_its:
                H = _hess(P, PF, FF, n, lamu, R)
                if Hstore is not None:
                    Hstore[rt] = H
            step = -torch.linalg.solve(H, G.unsqueeze(-1)).squeeze(-1)
            e_try = e + alpha[:, None] * step
            Jn, Gn, Pn, PFn = _obj_grad(e_try, Sc, cbc, n, F, b, lamu)
            ok = Jn <= J + 1e-6 * J.abs().clamp_min(1.0)
            e[ok] = e_try[ok]; J[ok] = Jn[ok]; G[ok] = Gn[ok]
            if any(j > it for j in refresh_its):                     # P only needed for a later Hessian refresh
                P[ok] = Pn[ok]; PF[ok] = PFn[ok]
            alpha = torch.where(ok, torch.clamp(alpha * 2, max=1.0), alpha * 0.5)
            del Pn, PFn
        E[rt] = e; Jt[rt] = J; gn[rt] = G.norm(dim=1) / n
        del P, PF
    return E, Jt, gn


def grad_Fb(Cc, Ec, F, b):
    """-LL of the rows Cc (no ridge) and its gradient w.r.t. F and b, for user vectors Ec."""
    torch = _torch()
    n = _t(np.asarray(Cc.sum(1)).ravel())
    L = Ec @ F.T
    L += b
    lse = torch.logsumexp(L, 1)
    L -= lse[:, None]
    L.exp_()
    L *= n[:, None]                                                   # n_u P_ui
    En = Ec.numpy()
    gF = L.T @ Ec - _t(Cc.T @ En)
    gb = L.sum(0) - _t(np.asarray(Cc.sum(0)).ravel())
    nll = float((n * lse).sum()) - float(((Cc @ F.numpy()) * En).sum()) - float((Cc @ b.numpy()).sum())
    return gF, gb, nll


class _Adam:
    def __init__(self, params, lr, b1=0.9, b2=0.999, eps=1e-8):
        torch = _torch()
        self.m = [torch.zeros_like(p) for p in params]; self.v = [torch.zeros_like(p) for p in params]
        self.lr, self.b1, self.b2, self.eps, self.t = lr, b1, b2, eps, 0

    def step(self, params, grads):
        self.t += 1
        c1, c2 = 1 - self.b1 ** self.t, 1 - self.b2 ** self.t
        for p, g, m, v in zip(params, grads, self.m, self.v):
            m.mul_(self.b1).add_(g, alpha=1 - self.b1); v.mul_(self.b2).addcmul_(g, g, value=1 - self.b2)
            p.sub_(self.lr * (m / c1) / ((v / c2).sqrt() + self.eps))


def fit(C, R, cfg, tag=""):
    """Poisson / softmax MF of the count matrix C (users x items) at rank R with offsets. Returns numpy F, b, E."""
    torch = _torch()
    from scipy.sparse.linalg import svds
    torch.manual_seed(cfg["SEED"]); rng = np.random.default_rng(cfg["SEED"])
    nu, ni = C.shape
    n_u = np.asarray(C.sum(1)).ravel(); n_i = np.asarray(C.sum(0)).ravel(); ntot = float(n_u.sum())
    # init: r5b_expo's SVD basis of the binary pattern (row/col^0.5), factor 0 (popularity) dropped
    Cb = C.copy(); Cb.data[:] = 1
    r = np.asarray(Cb.sum(1)).ravel(); cc = np.asarray(Cb.sum(0)).ravel()
    Mn = sp.diags(1 / np.maximum(r, 1) ** 0.5) @ Cb @ sp.diags(1 / np.maximum(cc, 1) ** 0.5)
    _, s, Vt = svds(Mn.astype(np.float64), k=R + 1, random_state=0); o = np.argsort(-s)
    F0 = Vt[o[1:]].T * np.sqrt(s[o[1:]]); seen = n_i > 0
    F0 *= cfg["INIT_SCALE"] / (np.sqrt((F0[seen] ** 2).sum(1).mean()) + 1e-12)
    b0 = np.log(n_i + 0.1) - np.log((n_i + 0.1).sum())
    F, b = _t(F0), _t(b0)
    LAMU, LAMI, CH = cfg["LAMU"], cfg["LAMI"], cfg["CH"]
    Hs = torch.zeros(nu, R, R)
    E, J, gn = estep(C, F, b, torch.zeros(nu, R), LAMU, cfg["NFOLD"], CH, refresh_its=(0, cfg["NFOLD"] // 2), Hstore=Hs)
    obj = lambda: (float(J.sum()) + 0.5 * LAMI * float((F * F).sum())) / ntot
    hist = [obj()]
    log(f"  fit{tag}: {nu:,} x {ni:,}, nnz {C.nnz:,}, impressions {ntot:,.0f}, R {R}, active users "
        f"{(n_u > 0).sum():,}, items {seen.sum():,}; init J/imp {hist[0]:.5f} (|grad|/n {float(gn.mean()):.2e})")
    adam = _Adam([F, b], cfg["LR"]); act = np.flatnonzero(n_u > 0)
    for ep in range(cfg["EPOCHS"]):
        perm = rng.permutation(act)
        for lo in range(0, len(perm), CH):
            rr = perm[lo:lo + CH]
            gF, gb, _ = grad_Fb(C[rr], E[torch.from_numpy(rr)], F, b)
            Nc = float(n_u[rr].sum())
            adam.step([F, b], [gF / Nc + LAMI * F / ntot, gb / Nc])
        refresh = (0,) if (ep + 1) % max(cfg["HREF"], 1) == 0 else ()
        E, J, gn = estep(C, F, b, E, LAMU, cfg["ESTEP"], CH, refresh_its=refresh, Hstore=Hs)
        hist.append(obj())
        log(f"  fit{tag} epoch {ep + 1}/{cfg['EPOCHS']}: J/imp {hist[-1]:.5f} (d {hist[-1] - hist[-2]:+.5f}), "
            f"|F| rms {float(F.norm(dim=1)[torch.from_numpy(seen)].pow(2).mean().sqrt()):.3f}, "
            f"|e| rms {float(E[torch.from_numpy(act)].norm(dim=1).pow(2).mean().sqrt()):.3f}, |grad|/n {float(gn[torch.from_numpy(act)].mean()):.2e}")
    return dict(F=F.numpy().astype(np.float64), b=b.numpy().astype(np.float64), E=E.numpy().astype(np.float64),
                hist=hist, ntot=ntot)


def rotate(E, F):
    """A, B with (E A)(F B)' = E F', E A and F B orthogonal columns ordered by singular value."""
    Qe, Re = np.linalg.qr(E); Qf, Rf = np.linalg.qr(F)
    U, s, Vt = np.linalg.svd(Re @ Rf.T)
    A = np.linalg.pinv(Re) @ (U * np.sqrt(s)); B = np.linalg.pinv(Rf) @ (Vt.T * np.sqrt(s))
    return A, B, s


def foldin(Cev, F, b, cfg):
    """MLE user vector per count row (zero init; rows independent of every other row)."""
    torch = _torch()
    Ft, bt = _t(F), _t(b)
    nf = cfg["NFOLD"]
    E, J, gn = estep(Cev, Ft, bt, torch.zeros(Cev.shape[0], F.shape[1]), cfg["LAMU"], nf, cfg["CH"],
                     refresh_its=(0, nf // 2) if nf > 1 else (0,))
    return E.numpy().astype(np.float64), gn.numpy()


# ------------------------------------------------------------------------------------------------- features
def r5b_names():
    nm = []
    for a, b in BLOCKS:
        nm += [f"ex{a}_{b}", f"ex{a}_{b}_dmax", f"ex{a}_{b}_rk"]
    return sorted(nm + ["ex_cos", "ex_cos_dmax", "ex_unorm", "ex_nimp"] + [f"exd{j}" for j in range(1, 17)])


def _unit(A):
    return A / (np.linalg.norm(A, axis=-1, keepdims=True) + 1e-9)


def drop_in(eu, fi, nb_t, k=24):
    """r5b_expo.exposure_feats' formulas verbatim from `eu` (user vector per row) and `fi` (unit item vector per row)."""
    assert k == 24 and eu.shape[1] == k and fi.shape[1] == k
    n = len(eu); F = {}
    for a, b in BLOCKS:
        v = (eu[:, a:b] * fi[:, a:b]).sum(1); vv = v.reshape(-1, 10)
        F[f"ex{a}_{b}"] = v.astype(F32)
        F[f"ex{a}_{b}_dmax"] = (vv - vv.max(1, keepdims=True)).ravel().astype(F32)
        F[f"ex{a}_{b}_rk"] = vv.argsort(1).argsort(1).ravel().astype(F32)
    F["ex_cos"] = ((eu[:, 1:] * fi[:, 1:]).sum(1) / (np.linalg.norm(eu[:, 1:], axis=1) + 1e-9)).astype(F32)
    cv = F["ex_cos"].reshape(-1, 10)
    F["ex_cos_dmax"] = (cv - cv.max(1, keepdims=True)).ravel().astype(F32)
    F["ex_unorm"] = np.linalg.norm(eu[:, 1:17], axis=1).astype(F32)
    F["ex_nimp"] = np.log1p(nb_t).astype(F32)
    for j in range(1, 17):
        F[f"exd{j}"] = (eu[:, j] * fi[:, j] * np.sqrt(k)).astype(F32)
    assert sorted(F) == r5b_names() and len(F["ex_cos"]) == n
    return F


def pois_feats(base_u, base_i, tgt_u, tgt_i, first_mask, k=24, cnt="bin", cfg=CFG, uvecs=(UVEC,), exm=False, tag=""):
    """Same inputs as r5b_expo.exposure_feats. Returns ({uvec: drop-in dict} (k == 24 only), exm dict or None, info)."""
    base_u = np.asarray(base_u, np.int64); base_i = np.asarray(base_i, np.int64)
    tgt_u = np.asarray(tgt_u, np.int64); tgt_i = np.asarray(tgt_i, np.int64); first_mask = np.asarray(first_mask, bool)
    n = len(tgt_u); assert n % 10 == 0 and len(tgt_i) == n == len(first_mask)
    TU = tgt_u.reshape(-1, 10); assert (TU == TU[:, :1]).all(), "target rows are not events of 10"
    FM = first_mask.reshape(-1, 10); assert (FM == FM[:, :1]).all()
    assert len(np.unique(TU[FM[:, 0], 0])) == int(FM[:, 0].sum()), "first_mask marks > 1 event of a user"
    # the fit matrix: EXACTLY r5b_expo's (base impressions + the first scored slate of each user)
    C = count_matrix(np.r_[base_u, tgt_u[first_mask]], np.r_[base_i, tgt_i[first_mask]], NU, NI, cnt)
    m = fit(C, k - 1, cfg, tag)
    F, b, Efit = m["F"], m["b"], m["E"]
    A, B, s = rotate(Efit, F)
    smp = np.random.default_rng(0).choice(NU, 200, replace=False)
    err = np.abs((Efit[smp] @ A) @ (F[:500] @ B).T - Efit[smp] @ F[:500].T).max()
    assert err < 1e-3, f"rotation changed E F' ({err})"
    log(f"  fit{tag}: singular values of E F' {np.round(s[:6], 2)} ... {np.round(s[-3:], 2)}; rotation err {err:.1e}")
    # per-event fold-in on the event's OWN counts: user's base impressions (< cutoff) + its own slate
    nev = n // 10; evu = TU[:, 0]
    Bm = count_matrix(base_u, base_i, NU, NI, cnt)
    Sown = sp.csr_matrix((np.ones(n, F32), (np.repeat(np.arange(nev), 10), tgt_i)), shape=(nev, NI))
    Cev = (Bm[evu] + Sown).tocsr(); Cev.sum_duplicates()
    if cnt == "bin":
        Cev.data[:] = 1
    Eev, gn = foldin(Cev, F, b, cfg)
    log(f"  fold-in{tag}: {nev:,} events, |grad|/n mean {gn.mean():.2e} max {gn.max():.2e}")
    er = np.repeat(Eev @ A, 10, 0); Fr = F @ B                     # rotated user (per row) and item factors
    fr = Fr[tgt_i]; nb = np.bincount(base_u, minlength=NU).astype(F32)
    info = dict(hist=m["hist"], ntot=m["ntot"], nnz=int(C.nnz), sv=s.tolist(), foldin_grad=float(gn.mean()), cnt=cnt, k=k,
                cfg=cfg)
    fm_ev = FM[:, 0]                                                # fold-in vs fit for the users whose fit row = own counts
    if fm_ev.any():
        same = np.flatnonzero(fm_ev)
        fit_dot = ((Efit[evu[same]] @ A)[:, None, :] * Fr[tgt_i.reshape(-1, 10)[same]]).sum(2).ravel()
        fold_dot = (er.reshape(-1, 10, k - 1)[same] * Fr[tgt_i.reshape(-1, 10)[same]]).sum(2).ravel()
        info["rho_fold_fit_first"] = float(np.corrcoef(fit_dot, fold_dot)[0, 1])
        log(f"  fold-in{tag} vs fit vectors on first events (base counts may differ only for later events): "
            f"corr of e.f {info['rho_fold_fit_first']:.4f}")
    D = {}
    if k == 24:
        Fu = _unit(np.c_[np.zeros(NI), Fr])                           # slot 0 = popularity (in b_i), as r5b drops it
        fi = Fu[tgt_i]
        for uv in uvecs:
            if uv == "fold":
                eu = np.c_[np.zeros(n), er]
            else:                                                     # r5b's profile on the Poisson item vectors
                Pb = np.zeros((NU, k)); np.add.at(Pb, base_u, Fu[base_i])
                own = fi.reshape(-1, 10, k).sum(1)
                eu = (Pb[tgt_u] + np.repeat(own, 10, 0)) / (nb[tgt_u] + 10)[:, None]
            D[uv] = drop_in(eu, fi, nb[tgt_u], k)
    X = None
    if exm:
        dot = (er * fr).sum(1); un = np.linalg.norm(er, axis=1)
        cos = dot / (un * np.linalg.norm(fr, axis=1) + 1e-9); cv = cos.reshape(-1, 10)
        X = {"exm_cos": cos, "exm_dot": dot, "exm_rate": b[tgt_i] + dot,
             "exm_cos_rk": cv.argsort(1).argsort(1).ravel(), "exm_cos_dmax": (cv - cv.max(1, keepdims=True)).ravel(),
             "exm_unorm": un, "exm_nimp": np.log1p(nb[tgt_u])}
        X = {kk: v.astype(F32) for kk, v in X.items()}
    return D, X, info


# ------------------------------------------------------------------------------------------------- metrics
def within_ev(s, y):
    """box/box4_mixexpo.py within(): per clicked event, (rank of the clicked row - 1) / 9."""
    from scipy.stats import rankdata
    E_ = len(s) // 10; S = np.asarray(s, np.float64).reshape(E_, 10); Y = np.asarray(y).reshape(E_, 10); c = Y.sum(1) > 0
    r = np.apply_along_axis(rankdata, 1, S[c])
    return ((r * Y[c]).sum(1) - 1) / 9


def within(s, y):
    return float(within_ev(s, y).mean())


def load_pool():
    POOL = _E("POOL", "adx/pool_rg/pool_r6_rg.npz")
    T = np.load("data/train.npz"); Z = np.load(POOL)
    r_ev, r_user, r_item, e_ts, r_click = (T[k] for k in ("r_ev", "r_user", "r_item", "e_ts", "r_click"))
    vri = Z["va_rowidx"].astype(np.int64); y = Z["y_va"].astype(np.int8)
    ev = r_ev[vri]; EV = ev.reshape(-1, 10)
    assert len(vri) == 479090 and (EV == EV[:, :1]).all() and len(np.unique(EV[:, 0])) == len(EV), "pool rows/events"
    assert (r_click[vri] == y).all(), "pool label / row alignment"
    assert (e_ts[ev] >= C4).all(), "a scored event before C4"
    tu, ti = r_user[vri].astype(np.int64), r_item[vri].astype(np.int64)
    assert len(np.unique(tu.reshape(-1, 10)[:, 0])) == len(EV), "one event per user expected"
    base = e_ts[r_ev] < C4
    assert (e_ts[r_ev[base]] < C4).all() and not np.isin(np.flatnonzero(base), vri).any()
    return dict(y=y, ev=ev, tu=tu, ti=ti, bu=r_user[base].astype(np.int64), bi=r_item[base].astype(np.int64), vri=vri)


def residual(y, ev, base, arms, rounds, nt):
    """box/box3_resmine.py: per-fold logistic calibration of the base as init_score, LightGBM on the arm's columns
    learns the residual only; shallow arm (7 leaves, min 2000). Returns {arm: {rounds: oof}} and the calibrated oof."""
    import lightgbm as lgb
    import pandas as pd
    from scipy.stats import norm
    from sklearn.linear_model import LogisticRegression
    fold = (ev.astype(np.int64) * np.int64(2654435761) % 2**32) % 4
    D = pd.DataFrame({"e": ev, "p": base})
    D["p_dmax"] = D.p - D.groupby("e").p.transform("max")
    lp = np.log(np.clip(base, 1e-6, 1)); D["p_lse"] = pd.Series(np.exp(lp)).groupby(ev).transform("sum").values
    zb = norm.ppf((pd.Series(base).rank().values - 0.5) / len(base))
    ZB = np.c_[zb, zb ** 2, D.p_dmax.values, np.log(D.p_lse.values)]
    P = dict(objective="binary", learning_rate=0.01, num_leaves=7, min_data_in_leaf=2000, feature_fraction=0.8,
             bagging_fraction=0.8, bagging_freq=1, lambda_l2=10, num_threads=nt, verbose=-1, seed=0)
    init = []
    o0 = np.zeros(len(y))
    for f in range(4):
        tr, te = fold != f, fold == f
        lr = LogisticRegression(C=100, max_iter=500).fit(ZB[tr], y[tr])
        init.append((lr.decision_function(ZB[tr]), lr.decision_function(ZB[te]))); o0[te] = init[-1][1]
    out = {}
    for name, X in arms.items():
        out[name] = {r: np.zeros(len(y)) for r in rounds}
        for f in range(4):
            tr, te = fold != f, fold == f
            bst = lgb.train(P, lgb.Dataset(X[tr], y[tr], init_score=init[f][0]), max(rounds))
            for r in rounds:
                out[name][r][te] = init[f][1] + bst.predict(X[te], raw_score=True, num_iteration=r)
    return out, o0, fold


# ------------------------------------------------------------------------------------------------- modes
def mode_selftest():
    torch = _torch()
    rng = np.random.default_rng(1); nu, ni, R = 400, 300, 3
    Et = rng.normal(0, 0.8, (nu, R)); Ftr = rng.normal(0, 0.8, (ni, R)); bt = rng.normal(0, 1, ni)
    L = bt + Et @ Ftr.T; P = np.exp(L - L.max(1, keepdims=True)); P /= P.sum(1, keepdims=True)
    nn = rng.poisson(40, nu) + 5; nn[:7] = 0                          # a few empty users
    cnt = np.array([rng.multinomial(k, p) for k, p in zip(nn, P)])
    C = sp.csr_matrix(cnt.astype(F32))
    # 1. gradient vs autograd
    E = torch.tensor(rng.normal(0, 0.5, (nu, R)), dtype=torch.float64)
    F = torch.tensor(rng.normal(0, 0.5, (ni, R)), dtype=torch.float64, requires_grad=True)
    b = torch.tensor(rng.normal(0, 1, ni), dtype=torch.float64, requires_grad=True)
    Ct = torch.tensor(cnt, dtype=torch.float64)
    Lt = b + E @ F.T
    nll = (Ct.sum(1) * torch.logsumexp(Lt, 1)).sum() - (Ct * Lt).sum(); nll.backward()
    gF, gb, nll2 = grad_Fb(C, E.float(), F.detach().float(), b.detach().float())
    rel = lambda a, c: float((a - c).norm() / (c.norm() + 1e-12))
    eF, eb = rel(gF.double(), F.grad), rel(gb.double(), b.grad)
    assert eF < 1e-3 and eb < 1e-3 and abs(nll2 - float(nll)) / abs(float(nll)) < 1e-4, (eF, eb, nll2, float(nll))
    log(f"selftest grad: F rel err {eF:.1e}, b rel err {eb:.1e}, nll {nll2:.2f} vs {float(nll):.2f}")
    # 2. E-step gradient vs autograd, convergence
    e = torch.tensor(rng.normal(0, 0.3, (nu, R)), dtype=torch.float32, requires_grad=True)
    Ff, bf = F.detach().float(), b.detach().float()
    Sc = _t(C @ Ff.numpy()); cbc = _t(C @ bf.numpy()); n = _t(np.asarray(C.sum(1)).ravel())
    J, G, _, _ = _obj_grad(e.detach().clone(), Sc, cbc, n, Ff, bf, 1.0)
    Je = (n * torch.logsumexp(bf + e @ Ff.T, 1) - cbc - (Sc * e).sum(1) + 0.5 * (e * e).sum(1)).sum(); Je.backward()
    assert rel(G, e.grad) < 1e-3 and abs(float(J.sum()) - float(Je)) / abs(float(Je)) < 1e-4
    E1, J1, g1 = estep(C, Ff, bf, torch.zeros(nu, R), 1.0, 8, 64, refresh_its=(0, 4))
    assert float(g1.max()) < 1e-3 and float(E1[:7].abs().max()) == 0, (float(g1.max()),)
    log(f"selftest estep: max |grad|/n {float(g1.max()):.1e} after 8 Newton steps (chunks of 64)")
    # 3. fit recovers the truth; J falls
    cfg = dict(CFG, EPOCHS=60, CH=64, LR=0.05, NFOLD=6, ESTEP=2, HREF=2)
    m = fit(C, R, cfg, " selftest")
    h = np.array(m["hist"]); assert h[-1] < h[0] and (np.diff(h) <= 1e-3).mean() > 0.8, h
    act = nn > 0
    Lf = m["b"] + m["E"] @ m["F"].T
    cen = lambda X: X - X.mean(1, keepdims=True)
    rho = np.corrcoef(cen(Lf)[act].ravel(), cen(L)[act].ravel())[0, 1]
    assert rho > 0.7, rho
    # 4. fold-in on the fit rows reproduces the fit's user vectors; rotation identity
    Ef, _ = foldin(C, m["F"], m["b"], dict(cfg, NFOLD=10))
    rr = np.corrcoef((Ef @ m["F"].T)[act].ravel(), (m["E"] @ m["F"].T)[act].ravel())[0, 1]
    A, B, s = rotate(m["E"], m["F"])
    err = np.abs((m["E"] @ A) @ (m["F"] @ B).T - m["E"] @ m["F"].T).max()
    assert rr > 0.995 and err < 1e-6, (rr, err)
    log(f"selftest fit: J/imp {h[0]:.4f} -> {h[-1]:.4f}, centred logit corr vs truth {rho:.3f}, fold-in vs fit {rr:.5f}, "
        f"rotation err {err:.1e}")
    # 5. drop-in names
    D = drop_in(rng.normal(size=(40, 24)), _unit(rng.normal(size=(40, 24))), np.ones(40))
    assert sorted(D) == r5b_names() and len(D) == 38
    try:
        sys.path.insert(0, os.getcwd()); from r5b_expo import BLOCKS as RB
        assert tuple(RB) == BLOCKS, "r5b_expo.BLOCKS changed"
    except ImportError:
        log("selftest: r5b_expo not importable here (name check vs the module skipped)")
    print("SELFTEST_OK", flush=True)


def mode_base(out):
    """cwd = the box repo root: box/gate.py's pool + kept blend on the pool val rows (as box3_resmine.py builds it)."""
    sys.argv = ["gate.py", "show"]; g = {}
    exec(open("box/gate.py").read().split("if a.cmd")[0], g)
    v = np.asarray(g["blend"](g["pool"]("va")), np.float64)
    names = [k["name"] for k in g["kept"]]; paths = [k["val"] for k in g["kept"]]
    assert v.shape == (479090,), v.shape
    os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)
    np.save(out, v); json.dump(dict(kept=names, val=paths), open(out + ".json", "w"), indent=1)
    j20 = any("l15_l14hgxm" in p for p in paths)
    log(f"base: pool + kept {names} -> {out}; J20 l15_l14hgxm in kept: {j20}")
    if not j20:
        print("BASE_NOTE: the kept blend does not hold box2_l15_l14hgxm_va.npy (J20); the spec's residual base includes it. "
              "Set BASE=<npy> to a blend that does, or read the residual as over the current kept blend.", flush=True)


def mode_fitarm(name, k, cnt):
    k = int(k); P = load_pool()
    os.makedirs(WD, exist_ok=True)
    log(f"B12 fitarm {name}: K {k} (R {k - 1}) CNT {cnt} cfg {CFG}; base impressions {len(P['bu']):,}, scored rows "
        f"{len(P['tu']):,}")
    D, X, info = pois_feats(P["bu"], P["bi"], P["tu"], P["ti"], np.ones(len(P["tu"]), bool), k, cnt,
                            uvecs=("fold", "prof") if k == 24 else (), exm=True, tag=f" {name}")
    if k == 24:
        X["di_ex_cos"] = D["fold"]["ex_cos"]; X["dp_ex_cos"] = D["prof"]["ex_cos"]
        X["di_ex1_17"] = D["fold"]["ex1_17"]
    for c, v in X.items():
        assert np.isfinite(v).all(), c
    np.savez(f"{WD}/pre_{name}.npz", **X)
    info["within"] = {c: within(v, P["y"]) for c, v in X.items() if not c.endswith(("_rk", "_nimp", "_unorm"))}
    json.dump(info, open(f"{WD}/pre_{name}.json", "w"), indent=1)
    log(f"FITARM_OK {name}: within " + " ".join(f"{c} {v:.4f}" for c, v in info["within"].items()))


EXM7 = ["exm_cos", "exm_dot", "exm_rate", "exm_cos_rk", "exm_cos_dmax", "exm_unorm", "exm_nimp"]


def mode_eval(base_path):
    from sklearn.metrics import roc_auc_score
    sys.path.insert(0, os.getcwd())
    from r5b_expo import exposure_feats
    P = load_pool(); y = P["y"]
    MAIN = _E("MAIN", "k24"); RR = [int(x) for x in _E("RROUNDS", "20" if SMOKE else "250,500").split(",")]
    Fr = exposure_feats(P["bu"], P["bi"], P["tu"], P["ti"], np.ones(len(P["tu"]), bool))
    w0 = within(Fr["ex_cos"], y)
    rep = abs(w0 - 0.5696) <= 5e-4
    print(f"REPRO r5b ex_cos within {w0:.4f} vs box4 mixexpo 0.5696: {'ok' if rep else 'REPRO_MISMATCH'}", flush=True)
    arms = {}
    for f in sorted(os.listdir(WD)):
        m = re.fullmatch(r"pre_(.+)\.npz", f)
        if m:
            arms[m.group(1)] = dict(np.load(f"{WD}/{f}"))
    assert MAIN in arms, f"main arm {MAIN} missing in {WD} ({list(arms)})"
    print(f"within-AUC on {int((y.reshape(-1, 10).sum(1) > 0).sum()):,} clicked pool events (r5b ex_cos {w0:.4f}, "
          f"ex1_17 {within(Fr['ex1_17'], y):.4f}):", flush=True)
    for a, X in arms.items():
        print(f"  {a:10s} " + " ".join(f"{c} {within(X[c], y):.4f}" for c in
                                      ["exm_cos", "exm_dot", "exm_rate", "di_ex_cos", "dp_ex_cos", "di_ex1_17"] if c in X),
              flush=True)
    wv0 = within_ev(Fr["ex_cos"], y); wv1 = within_ev(arms[MAIN]["exm_cos"], y)
    rng = np.random.default_rng(0); bs = []
    for _ in range(200):
        ix = rng.integers(0, len(wv0), len(wv0)); bs.append(wv1[ix].mean() - wv0[ix].mean())
    w1 = float(wv1.mean()); dw = w1 - w0
    print(f"MAIN {MAIN} exm_cos within {w1:.4f}: delta vs r5b ex_cos {dw:+.4f} [{np.percentile(bs, 2.5):+.4f}, "
          f"{np.percentile(bs, 97.5):+.4f}] (paired event bootstrap, 200)", flush=True)
    # residual over the calibrated kept blend
    base = np.load(base_path).astype(np.float64).ravel(); assert base.shape == (479090,), base.shape
    print(f"residual base {base_path}: AUC {roc_auc_score(y, base):.5f}", flush=True)
    R5B7 = ["ex_cos", "ex_cos_dmax", "ex1_17", "ex1_17_rk", "ex17_24", "ex_unorm", "ex_nimp"]
    XA = {f"{MAIN}_exm7": np.column_stack([arms[MAIN][c] for c in EXM7]).astype(np.float64),
          "r5b7_control": np.column_stack([Fr[c] for c in R5B7]).astype(np.float64)}
    out, o0, fold = residual(y, P["ev"], base, XA, RR, NT)
    fa = lambda p: np.array([roc_auc_score(y[fold == f], p[fold == f]) for f in range(4)])
    f0 = fa(o0)
    print(f"calibrated base {roc_auc_score(y, o0):.5f} folds {np.round(f0, 5)}", flush=True)
    res = {}
    for a in XA:
        for r in RR:
            d = fa(out[a][r]) - f0; res[(a, r)] = d
            print(f"  {a:14s} R{r}: {roc_auc_score(y, out[a][r]):.5f}  delta vs calib {d.mean():+.5f} folds "
                  f"{np.round(d, 5)} ({int((d > 0).sum())}/4)", flush=True)
    d = res[(f"{MAIN}_exm7", RR[0])]; k4 = int((d > 0).sum())
    dc = d - res[("r5b7_control", RR[0])]
    print(f"  {MAIN}_exm7 minus r5b7_control at R{RR[0]}: {dc.mean():+.5f} folds {np.round(dc, 5)}", flush=True)
    if not rep:
        v = "REPRO_MISMATCH (harness rows differ from box4 mixexpo: do not read)"
    elif w1 >= w0 + 0.010 and d.mean() >= 1e-4 and k4 == 4:
        v = "PASS"
    elif dw < 0.003 or d.mean() < 5e-5:
        v = "DEAD"
    else:
        v = "PARK"
    print(f"VERDICT B12: {v} | within {w1:.4f} ({dw:+.4f} over SVD {w0:.4f}; PASS bar {w0 + 0.010:.4f}) | residual R{RR[0]} "
          f"{d.mean():+.5f} ({k4}/4; bar +0.00010 4/4) | main {MAIN}", flush=True)


def mode_build():
    sys.path.insert(0, os.getcwd())
    from r5b_expo import first_event_mask
    MODE = _E("MODE", "val"); assert MODE in ("val", "final"), MODE
    SRC, PEXPO, OUT = _E("SRC"), _E("PEXPO"), _E("OUT")
    assert SRC and PEXPO and (OUT or SMOKE), "build needs SRC, PEXPO, OUT"
    k = int(_E("K", 24)); cnt = _E("CNT", "bin"); assert k == 24, "drop-in needs K 24"
    T = dict(np.load("data/train.npz")); r_ts = T["e_ts"][T["r_ev"]]
    if MODE == "val":
        PRE = _E("PRE", "v_"); Rtr = np.load(f"{SRC}/{PRE}Rtr.npy"); Rte = np.load(f"{SRC}/{PRE}Rva.npy"); c_te = C4
        te_u, te_i, te_ts = T["r_user"][Rte], T["r_item"][Rte], r_ts[Rte]; yte = T["r_click"][Rte]
    else:
        Ev = dict(np.load("data/eval.npz"))
        Rtr = np.load(f"{SRC}/final_Rtr.npy"); Rte = np.load(f"{SRC}/final_Rev.npy"); c_te = C7; yte = None
        te_u, te_i, te_ts = Ev["r_user"][Rte], Ev["r_item"][Rte], Ev["e_ts"][Ev["r_ev"][Rte]]
        assert r_ts.max() < C7 and Ev["e_ts"].min() >= C7
    z = np.load(PEXPO); pn = [str(x) for x in z["names"]]; rn = r5b_names(); nx = len(rn)
    assert pn[:nx] == rn, f"production expo names differ from r5b_expo's: {pn[:nx]}"
    assert len(z["Ftr"]) == len(Rtr) and len(z["Ate"]) == len(Rte), "production expo rows != cache rows"
    ets = r_ts[Rtr]
    blk = np.zeros(len(Rtr), int); starts = np.r_[0, np.flatnonzero(np.diff(ets) < 0) + 1]
    for bb, s in enumerate(starts):
        blk[s:] = bb + 1
    assert ((ets >= T0 + blk * DAY)).all(), "a training row lies before its block's cutoff"
    log(f"B12 build {MODE}: SRC {SRC}, production {PEXPO} ({len(pn)} cols, {nx} r5b + {len(pn) - nx} Q23), K {k} CNT {cnt} "
        f"UVEC {UVEC} cfg {CFG}; train blocks {[(d, int((blk == d).sum())) for d in np.unique(blk)]}, test {len(Rte):,}")

    def block(c, u, i, ts, tag):
        assert (ts >= c).all(), f"{tag}: a target event before its cutoff"
        bm = r_ts < c; assert bm.any()
        fm = first_event_mask(u, ts)
        D, _, info = pois_feats(T["r_user"][bm], T["r_item"][bm], u, i, fm, k, cnt, uvecs=(UVEC,), tag=f" {tag}")
        return np.column_stack([D[UVEC][nm] for nm in rn]).astype(F32), info

    infos = {}
    Ate_new, infos["test"] = block(c_te, te_u, te_i, te_ts, f"{MODE} test c={c_te}")
    j = rn.index("ex_cos"); old = z["Ate"][:, j]; new = Ate_new[:, j]
    msg = f"test block ex_cos: corr new vs production {np.corrcoef(old, new)[0, 1]:.4f}"
    if yte is not None:
        msg += f"; within-AUC production {within(old, yte):.4f} -> Poisson {within(new, yte):.4f} (val rows, log only)"
    log(msg)
    if SMOKE:
        assert Ate_new.shape == (len(Rte), nx) and np.isfinite(Ate_new).all()
        print(f"BUILD_SMOKE_OK test block {Ate_new.shape}, names = production's first {nx}", flush=True)
        return
    Ftr = np.array(z["Ftr"], dtype=F32, copy=True); Ate = np.array(z["Ate"], dtype=F32, copy=True)
    Ate[:, :nx] = Ate_new
    for d in np.unique(blk):
        m = np.flatnonzero(blk == d); rr = Rtr[m]; c = T0 + int(d) * DAY
        Ftr[m, :nx], infos[f"day{d}"] = block(c, T["r_user"][rr], T["r_item"][rr], r_ts[rr], f"{MODE} day {d} c={c}")
    assert np.isfinite(Ftr).all() and np.isfinite(Ate).all()
    os.makedirs(os.path.dirname(os.path.abspath(OUT)), exist_ok=True)
    np.savez(OUT + ".tmp.npz", Ate=Ate, Ftr=Ftr, names=np.array(pn)); os.replace(OUT + ".tmp.npz", OUT)
    json.dump(dict(mode=MODE, src=SRC, pexpo=PEXPO, k=k, cnt=cnt, uvec=UVEC, cfg=CFG, fits=infos), open(OUT + ".b12", "w"),
              indent=1)
    print(f"BUILD_OK wrote {OUT} ({Ftr.shape[0]:,} train / {Ate.shape[0]:,} test rows, {Ftr.shape[1]} cols; Q23 from "
          f"production)", flush=True)


def mode_loo(boxroot, sib, outdir):
    boxroot = os.path.abspath(boxroot); kept = json.load(open(f"{boxroot}/box/kept.json"))
    names = [k["name"] for k in kept]
    assert sib in names, f"{sib} not in kept {names}"
    ab = lambda p: p if os.path.isabs(p) else os.path.join(boxroot, p)
    new = []
    for k in kept:
        if k["name"] != sib:
            k = dict(k)
            for f in ("val", "val_rows"):
                k[f] = ab(k[f])
            k["ev"] = ",".join(ab(p) for p in k["ev"].split(",")); k["ev_rows"] = ab(k["ev_rows"])
            new.append(k)
    os.makedirs(f"{outdir}/box", exist_ok=True)
    for d in ("adx", "data"):
        if not os.path.exists(f"{outdir}/{d}"):
            os.symlink(f"{boxroot}/{d}", f"{outdir}/{d}")
    json.dump(new, open(f"{outdir}/box/kept.json", "w"), indent=1)
    print(f"LOO_OK {outdir}: kept minus {sib} = {[k['name'] for k in new]}", flush=True)


def mode_net(arm_f, ctl_f, bar=1e-4):
    num = r"[-+]?(?:\d+\.?\d*|\.\d+)(?:[eE][-+]?\d+)?"
    out = {}
    for tag, f in (("arm", arm_f), ("ctl", ctl_f)):
        txt = open(f).read()
        m = re.search(r"house refit: cand vs base (" + num + r") folds \[([^\]]*)\]", txt)
        if not m:
            print(f"B12 NET: no house line in {f}"); return 1
        fo = np.array([float(x) for x in re.findall(num, m.group(2))]); assert len(fo) == 4, f
        out[tag] = fo; print(f"  {tag}: house {fo.mean():+.5f} folds {np.round(fo, 5)}  ({f})")
    d = out["arm"] - out["ctl"]; k = int((d > 0).sum()); ok = d.mean() >= bar and k == 4
    print(f"B12 FAMILY VERDICT: {'PASS' if ok else 'FAIL'} net house {d.mean():+.5f} folds {np.round(d, 5)} ({k}/4 > 0); "
          f"bar >= +{bar:.5f} with 4/4")
    return 0


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else ""
    if cmd == "selftest":
        mode_selftest()
    elif cmd == "base":
        mode_base(sys.argv[2])
    elif cmd == "fitarm":
        mode_fitarm(*sys.argv[2:5])
    elif cmd == "eval":
        mode_eval(sys.argv[2])
    elif cmd == "build":
        mode_build()
    elif cmd == "loo":
        mode_loo(*sys.argv[2:5])
    elif cmd == "net":
        sys.exit(mode_net(sys.argv[2], sys.argv[3], *(float(x) for x in sys.argv[4:5])))
    else:
        print(__doc__); sys.exit(2)
