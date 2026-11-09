#!/usr/bin/env python3
"""Fine-tune item taste vectors with a within-event softmax ("which of these 10 was clicked?").

  score(user, j) = mean_h(V[h]) . V[j] + b[j]        (h = the user's previously clicked items)

V is shared between history items and candidates (like the SVD), initialised from the tuned SVD,
and trained only on clicked events with time < c, so there are no per-user parameters to overfit.
"""
import numpy as np

from mf import Adam, _scatter

F32 = np.float32


def finetune(V0, cand, click_pos, Hev, epochs=5, batch=20_000, lr=0.003, reg=1e-4, scale=3.0,
             seed=0, log=print, eval_fn=None, wt=None):
    """cand: (n_events x 10) item ids; click_pos: index 0..9 of the clicked one; Hev: (n_events x 20) history.
    wt: optional per-event loss weight (default 1)."""
    rng = np.random.default_rng(seed)
    V = (V0 * scale).astype(F32).copy()
    b = np.zeros((V.shape[0], 1), F32)
    opt = Adam([V, b], lr)
    n, NI = len(cand), V.shape[0]
    for ep in range(epochs):
        order = rng.permutation(n); tot = 0.0
        for s in range(0, n, batch):
            r = order[s:s + batch]; B = len(r)
            C, h = cand[r], Hev[r]
            ok = h >= 0
            cnt = np.maximum(ok.sum(1, keepdims=True), 1).astype(F32)
            q = (V[np.maximum(h, 0)] * ok[:, :, None]).sum(1) / cnt          # B x d
            Vc = V[C]                                                       # B x 10 x d
            z = np.einsum("bd,bkd->bk", q, Vc) + b[C, 0]
            z -= z.max(1, keepdims=True)
            p = np.exp(z); p /= p.sum(1, keepdims=True)
            w = np.ones(B, F32) if wt is None else wt[r]
            tot -= (w * np.log(p[np.arange(B), click_pos[r]] + 1e-9)).sum()
            g = p; g[np.arange(B), click_pos[r]] -= 1; g *= w[:, None] / B   # dL/dz, B x 10
            gq = np.einsum("bk,bkd->bd", g, Vc)                             # B x d
            gV = _scatter(C.ravel(), (g[:, :, None] * q[:, None, :]).reshape(-1, V.shape[1]), NI)
            hh = h[ok]
            gV += _scatter(hh, np.repeat(gq / cnt, ok.sum(1), axis=0), NI)
            touched = np.bincount(np.concatenate([C.ravel(), hh]), minlength=NI)[:, None]
            gV += (reg / B) * V * touched
            gb = np.bincount(C.ravel(), weights=g.ravel(), minlength=NI).astype(F32)[:, None]
            opt.step([gV, gb])
        extra = eval_fn(V, b) if eval_fn else ""
        log(f"    softmax-ft epoch {ep+1}/{epochs}: loss {tot/n:.4f} {extra}")
    return V, b


if __name__ == "__main__":
    import sys
    sys.argv = sys.argv[:1]
    import taste_exp as X
    P, T = X.P, X.T
    c = X.c
    Vn = X.embed(12, 0.4, 0.35)
    # training events: clicked train events before c
    allH, _, _ = P.padded_hist(T, np.arange(len(T["e_ts"])))
    o = np.argsort(T["r_ev"], kind="stable")
    items_by_ev = T["r_item"][o].reshape(-1, 10); y_by_ev = T["r_click"][o].reshape(-1, 10)
    tr = np.where((T["e_ts"] < c) & (y_by_ev.max(1) == 1))[0]
    cand, cpos, Htr = items_by_ev[tr], y_by_ev[tr].argmax(1), allH[tr]
    print(f"training events: {len(tr):,}", flush=True)

    def ev_fn(V, b):
        Vn_ = V  # unnormalised: scores include vector norms
        ue = T["e_user"][X.evs]
        Q = np.zeros((P.NU, V.shape[1]), F32); cntu = np.bincount(X.lu, minlength=P.NU)[:, None]
        np.add.at(Q, X.lu, V[X.li]); Q /= np.maximum(cntu, 1)
        s = np.einsum("rd,rd->r", Q[ue][X.ev_local], V[X.it]) + b[X.it, 0]
        return f"val within-AUC full-log {X.within_auc(s):.4f}"

    import os
    cfgs = [dict(lr=0.003, reg=1e-4, epochs=20, extra=0), dict(lr=0.003, reg=1e-4, epochs=14, extra=4),
            dict(lr=0.006, reg=1e-4, epochs=14, extra=0)]
    for kw in cfgs:
        extra = kw.pop("extra")
        V0 = Vn if extra == 0 else np.hstack([Vn, np.random.default_rng(1).standard_normal((len(Vn), extra)).astype(F32) * 0.05])
        print(kw, "extra dims", extra, flush=True)
        _V = finetune(V0, cand, cpos, Htr, eval_fn=ev_fn, **kw)


def finetune_roc(V0, cand, click_pos, A_idx, A_list, epochs=8, batch=20_000, lr=0.003, reg=1e-4,
                 scale=3.0, seed=0, log=print, eval_fn=None, b0=None):
    """Like finetune(), but the user query is q = A[u] @ V with a sparse per-user weight row
    (clicks positive, skipped items negative), built only from data before the event's day.
    A_idx: per training event (matrix index, user row); A_list: list of sparse (NU x NI) csr matrices."""
    rng = np.random.default_rng(seed)
    V = (V0 * scale).astype(F32).copy()
    b = np.zeros((V.shape[0], 1), F32) if b0 is None else b0.copy()
    opt = Adam([V, b], lr)
    n, NI = len(cand), V.shape[0]
    mats, urow = A_idx
    for ep in range(epochs):
        order = rng.permutation(n); tot = 0.0
        for s in range(0, n, batch):
            r = order[s:s + batch]; B = len(r)
            C = cand[r]
            q = np.zeros((B, V.shape[1]), F32)
            parts = []
            for mi in np.unique(mats[r]):
                sel = np.where(mats[r] == mi)[0]
                Ar = A_list[mi][urow[r[sel]]]
                q[sel] = Ar @ V
                parts.append((sel, Ar))
            Vc = V[C]
            z = np.einsum("bd,bkd->bk", q, Vc) + b[C, 0]
            z -= z.max(1, keepdims=True)
            p = np.exp(z); p /= p.sum(1, keepdims=True)
            tot -= np.log(p[np.arange(B), click_pos[r]] + 1e-9).sum()
            g = p; g[np.arange(B), click_pos[r]] -= 1; g /= B
            gq = np.einsum("bk,bkd->bd", g, Vc)
            gV = _scatter(C.ravel(), (g[:, :, None] * q[:, None, :]).reshape(-1, V.shape[1]), NI)
            for sel, Ar in parts:
                gV += np.asarray(Ar.T @ gq[sel], dtype=F32)
            gV += (reg / B) * V * (np.bincount(C.ravel(), minlength=NI)[:, None] > 0)
            gb = np.bincount(C.ravel(), weights=g.ravel(), minlength=NI).astype(F32)[:, None]
            opt.step([gV, gb])
        extra = eval_fn(V, b) if eval_fn else ""
        log(f"    roc-ft epoch {ep+1}/{epochs}: loss {tot/n:.4f} {extra}")
    return V, b


def build_A(T, L_u, L_i, L_ts, cut, NU, NI, beta=0.8, k0=50):
    """Sparse user query weights from data strictly before `cut`: clicks (+1/n) minus skipped (beta*shrink/n)."""
    import scipy.sparse as sp
    k = np.searchsorted(L_ts, cut)
    cu, ci = L_u[:k], L_i[:k]
    nc = np.bincount(cu, minlength=NU).astype(np.float64)
    m = (T["r_ts"] < cut) & (T["r_click"] == 0)
    su, si = T["r_user"][m], T["r_item"][m]
    ns = np.bincount(su, minlength=NU).astype(np.float64)
    wc = 1 / np.maximum(nc[cu], 1)
    ws = -beta * (ns[su] / (ns[su] + k0)) / np.maximum(ns[su], 1)
    A = sp.csr_matrix((np.concatenate([wc, ws]).astype(F32), (np.concatenate([cu, su]), np.concatenate([ci, si]))),
                      shape=(NU, NI))
    A.sum_duplicates()
    return A


def finetune_nc(V0, cand, click_pos, Hev, epochs=8, batch=20_000, lr=0.003, reg=1e-4, scale=3.0,
                seed=0, log=print, eval_fn=None):
    """finetune() with a 'no click' outside option: logits [q.V[c_1]+b, ..., q.V[c_10]+b, a].
    click_pos = 10 marks a no-click event, so no-click events also train the item vectors."""
    rng = np.random.default_rng(seed)
    V = (V0 * scale).astype(F32).copy()
    b = np.zeros((V.shape[0], 1), F32)
    n, NI = len(cand), V.shape[0]
    # pre-fit the no-click utility with V fixed (1-D search), so V is not distorted while it converges
    sub = rng.choice(n, min(n, 100_000), replace=False)
    h = Hev[sub]; ok = h >= 0
    q = (V[np.maximum(h, 0)] * ok[:, :, None]).sum(1) / np.maximum(ok.sum(1, keepdims=True), 1)
    zc = np.einsum("bd,bkd->bk", q, V[cand[sub]])
    def nll(a_):
        z = np.concatenate([zc, np.full((len(sub), 1), a_)], 1); mx = z.max(1, keepdims=True)
        lse = mx[:, 0] + np.log(np.exp(z - mx).sum(1))
        return float((lse - z[np.arange(len(sub)), click_pos[sub]]).mean())
    grid = np.linspace(-2, 8, 101); a0 = grid[int(np.argmin([nll(x) for x in grid]))]
    log(f"    pre-fit no-click utility: {a0:+.2f}")
    a = np.array([[a0]], F32)
    opt = Adam([V, b, a], lr)
    for ep in range(epochs):
        order = rng.permutation(n); tot = 0.0
        for s in range(0, n, batch):
            r = order[s:s + batch]; B = len(r)
            C, h = cand[r], Hev[r]
            ok = h >= 0
            cnt = np.maximum(ok.sum(1, keepdims=True), 1).astype(F32)
            q = (V[np.maximum(h, 0)] * ok[:, :, None]).sum(1) / cnt
            Vc = V[C]
            z = np.concatenate([np.einsum("bd,bkd->bk", q, Vc) + b[C, 0], np.full((B, 1), a[0, 0], F32)], 1)
            z -= z.max(1, keepdims=True)
            p = np.exp(z); p /= p.sum(1, keepdims=True)
            tot -= np.log(p[np.arange(B), click_pos[r]] + 1e-9).sum()
            g = p; g[np.arange(B), click_pos[r]] -= 1; g /= B
            ga = g[:, 10].sum(); g = g[:, :10]
            gq = np.einsum("bk,bkd->bd", g, Vc)
            gV = _scatter(C.ravel(), (g[:, :, None] * q[:, None, :]).reshape(-1, V.shape[1]), NI)
            hh = h[ok]
            gV += _scatter(hh, np.repeat(gq / cnt, ok.sum(1), axis=0), NI)
            touched = np.bincount(np.concatenate([C.ravel(), hh]), minlength=NI)[:, None]
            gV += (reg / B) * V * touched
            gb = np.bincount(C.ravel(), weights=g.ravel(), minlength=NI).astype(F32)[:, None]
            opt.step([gV, gb, np.array([[ga]], F32)])
        extra = eval_fn(V, b) if eval_fn else ""
        log(f"    nc-ft epoch {ep+1}/{epochs}: loss {tot/n:.4f} no-click utility {a[0,0]:+.3f} {extra}")
    return V, b, a


def finetune_sphere(V0, cand, click_pos, Hev, epochs=6, batch=20_000, lr=0.003, radius=3.0,
                    seed=0, log=print, eval_fn=None):
    """finetune() constrained to the structure found in the data: no item bias, and every item
    vector kept at the same length (projected back onto the sphere after each Adam step)."""
    rng = np.random.default_rng(seed)
    V = (V0 / np.linalg.norm(V0, axis=1, keepdims=True) * radius).astype(F32)
    opt = Adam([V], lr)
    n, NI = len(cand), V.shape[0]
    for ep in range(epochs):
        order = rng.permutation(n); tot = 0.0
        for s in range(0, n, batch):
            r = order[s:s + batch]; B = len(r)
            C, h = cand[r], Hev[r]
            ok = h >= 0
            cnt = np.maximum(ok.sum(1, keepdims=True), 1).astype(F32)
            q = (V[np.maximum(h, 0)] * ok[:, :, None]).sum(1) / cnt
            Vc = V[C]
            z = np.einsum("bd,bkd->bk", q, Vc); z -= z.max(1, keepdims=True)
            p = np.exp(z); p /= p.sum(1, keepdims=True)
            tot -= np.log(p[np.arange(B), click_pos[r]] + 1e-9).sum()
            g = p; g[np.arange(B), click_pos[r]] -= 1; g /= B
            gq = np.einsum("bk,bkd->bd", g, Vc)
            gV = _scatter(C.ravel(), (g[:, :, None] * q[:, None, :]).reshape(-1, V.shape[1]), NI)
            hh = h[ok]
            gV += _scatter(hh, np.repeat(gq / cnt, ok.sum(1), axis=0), NI)
            opt.step([gV])
            V /= np.linalg.norm(V, axis=1, keepdims=True) / radius
        extra = eval_fn(V) if eval_fn else ""
        log(f"    sphere-ft epoch {ep+1}/{epochs}: loss {tot/n:.4f} {extra}")
    return V


def finetune_subspace(V0, cand, click_pos, Hev, d_keep=8, epochs=8, batch=20_000, lr=0.003, reg=1e-4,
                      scale=3.0, lam_max=1.0, seed=0, log=print, eval_fn=None):
    """finetune() in the full base dimension, plus a penalty lam * ||V P_perp||^2 that pushes item vectors
    into their top-d_keep principal subspace (recomputed each epoch); lam ramps up from 0 to lam_max."""
    rng = np.random.default_rng(seed)
    V = (V0 * scale).astype(F32).copy()
    b = np.zeros((V.shape[0], 1), F32)
    opt = Adam([V, b], lr)
    n, NI = len(cand), V.shape[0]
    for ep in range(epochs):
        lam = lam_max * ep / max(epochs - 1, 1)
        mu = V.mean(0); Wk = np.linalg.svd(V - mu, full_matrices=False)[2][:d_keep]
        Pperp = (np.eye(V.shape[1], dtype=F32) - Wk.T @ Wk).astype(F32)
        order = rng.permutation(n); tot = 0.0
        for s in range(0, n, batch):
            r = order[s:s + batch]; B = len(r)
            C, h = cand[r], Hev[r]
            ok = h >= 0
            cnt = np.maximum(ok.sum(1, keepdims=True), 1).astype(F32)
            q = (V[np.maximum(h, 0)] * ok[:, :, None]).sum(1) / cnt
            Vc = V[C]
            z = np.einsum("bd,bkd->bk", q, Vc) + b[C, 0]; z -= z.max(1, keepdims=True)
            p = np.exp(z); p /= p.sum(1, keepdims=True)
            tot -= np.log(p[np.arange(B), click_pos[r]] + 1e-9).sum()
            g = p; g[np.arange(B), click_pos[r]] -= 1; g /= B
            gq = np.einsum("bk,bkd->bd", g, Vc)
            gV = _scatter(C.ravel(), (g[:, :, None] * q[:, None, :]).reshape(-1, V.shape[1]), NI)
            hh = h[ok]
            gV += _scatter(hh, np.repeat(gq / cnt, ok.sum(1), axis=0), NI)
            touched = np.bincount(np.concatenate([C.ravel(), hh]), minlength=NI)[:, None]
            gV += (reg / B) * V * touched
            if lam > 0:
                gV += (lam / B) * ((V - mu) @ Pperp) * (touched > 0)
            gb = np.bincount(C.ravel(), weights=g.ravel(), minlength=NI).astype(F32)[:, None]
            opt.step([gV, gb])
        extra = eval_fn(V, b) if eval_fn else ""
        log(f"    subspace-ft epoch {ep+1}/{epochs} lam {lam:.2f}: loss {tot/n:.4f} {extra}")
    return V, b


def finetune_log(V0, cand, click_pos, s_user, A, l_user, l_item, imp_cdf, logw=0.3, epochs=16, batch=20_000,
                 lr=0.003, reg=1e-4, scale=3.0, seed=0, log=print):
    """finetune() with two changes (ft_loo.py; within-event +0.0045 on VAL_DAY=4):
    - the user query is the mean of ALL the user's logged clicks before the cutoff except this example's own click
      (A: NU x NI click counts before the cutoff; a history is a set, so later clicks are valid context);
    - the logged clicks that have no slate (warm-up period, ~58%) are extra examples at weight `logw`, with 9
      negatives drawn from the impression distribution (imp_cdf)."""
    rng = np.random.default_rng(seed)
    V = (V0 * scale).astype(F32).copy()
    b = np.zeros((V.shape[0], 1), F32)
    opt = Adam([V, b], lr)
    NI, d = V.shape
    nclk = np.asarray(A.sum(1)).ravel().astype(F32)
    s_item = cand[np.arange(len(cand)), click_pos]
    ns, nl = len(cand), len(l_item)
    for ep in range(epochs):
        kind = np.concatenate([np.zeros(ns, np.int8), np.ones(nl, np.int8)])
        idx = np.concatenate([np.arange(ns), np.arange(nl)])
        perm = rng.permutation(len(idx)); kind, idx = kind[perm], idx[perm]
        tot = 0.0
        for s in range(0, len(idx), batch):
            kk, ii = kind[s:s + batch], idx[s:s + batch]
            si, li = ii[kk == 0], ii[kk == 1]
            C = np.concatenate([cand[si], np.zeros((len(li), 10), cand.dtype)])
            pos = np.concatenate([click_pos[si], np.zeros(len(li), np.int64)])
            if len(li):
                C[len(si):, 0] = l_item[li]
                C[len(si):, 1:] = np.minimum(np.searchsorted(imp_cdf, rng.random((len(li), 9))), NI - 1)
            w = np.concatenate([np.ones(len(si), F32), np.full(len(li), logw, F32)])
            users = np.concatenate([s_user[si], l_user[li]])
            excl = np.concatenate([s_item[si], l_item[li]]).astype(np.int64)
            B = len(users)
            Ar = A[users]
            n = np.maximum(nclk[users] - 1, 1)[:, None]
            q = (np.asarray(Ar @ V, dtype=F32) - V[excl]) / n
            Vc = V[C]
            z = np.einsum("bd,bkd->bk", q, Vc) + b[C, 0]
            z -= z.max(1, keepdims=True)
            p = np.exp(z); p /= p.sum(1, keepdims=True)
            tot -= (w * np.log(p[np.arange(B), pos] + 1e-9)).sum()
            g = p; g[np.arange(B), pos] -= 1; g *= (w / B)[:, None]
            gq = np.einsum("bk,bkd->bd", g, Vc) / n
            gV = _scatter(C.ravel(), (g[:, :, None] * q[:, None, :]).reshape(-1, d), NI)
            gV += np.asarray(Ar.T @ gq, dtype=F32)
            gV -= _scatter(excl, gq, NI)
            gV += (reg / B) * V * (np.bincount(C.ravel(), minlength=NI)[:, None] > 0)
            gb = np.bincount(C.ravel(), weights=g.ravel(), minlength=NI).astype(F32)[:, None]
            opt.step([gV, gb])
        log(f"    log-ft epoch {ep+1}/{epochs}: loss {tot/(ns + logw * nl):.4f}")
    return V, b
