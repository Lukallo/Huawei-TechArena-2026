#!/usr/bin/env python3
"""Round 5b, H-C: Monte-Carlo EM for item vectors with users integrated out (fixed beta, gamma).

E-step: for every user, importance-sample the exact posterior over (u, c_u) given current V (as in r5b_is.py) and
keep K resampled draws. M-step: maximise the expected complete log-likelihood over V on the unit sphere (Adam, all
pre-cutoff events, 11-way; warm-up clicks as forced choices against 9 impression-rate companions).
Scored on VAL_DAY first events with the IS posterior predictive. On a twin it reports cos(V, V_true).

  VAL_DAY=4 DATA_DIR=data/twin_b5.75 MODE=em python r5b_em.py     # EM from the ft init
  VAL_DAY=4 DATA_DIR=data/twin_b5.75 MODE=trueU python r5b_em.py  # oracle: V fitted given the TRUE users
Env: ITERS, MEP (M-step epochs), K (draws), S (IS samples), BETA, GAMMA, C0, SDC, INIT ft|sphfit, WARM_W, OUT
"""
import os
import time

import numpy as np
import torch
from scipy.special import ive
from sklearn.metrics import roc_auc_score as AUC

t0 = time.time(); say = lambda *x: print(f"[{time.time() - t0:6.0f}s]", *x, flush=True)
env = os.environ.get
DATA = env("DATA_DIR", "data"); VD = int(env("VAL_DAY", 4)); MODE = env("MODE", "em")
ITERS = int(env("ITERS", 4)); MEP = int(env("MEP", 6)); K = int(env("K", 4)); S = int(env("S", 128))
WARM_W = float(env("WARM_W", 1.0)); LOO = int(env("LOO", 0)); LR = float(env("LR", 0.02)); KSC = float(env("KSC", 0.5))
torch.set_num_threads(int(env("N_THREADS", 12))); torch.manual_seed(0); rng = np.random.default_rng(0)
DAY, T0 = 86400, 1737331200; c = T0 + VD * DAY; D = 8
T = np.load(f"{DATA}/train.npz"); E = np.load(f"{DATA}/eval.npz"); NU, NI = 54456, 50000
truth = np.load(f"{DATA}/truth.npz") if os.path.exists(f"{DATA}/truth.npz") else None
unit = lambda A: A / (np.linalg.norm(A, axis=1, keepdims=True) + 1e-9)
b0, g0, c00, sd0 = truth["params"] if truth is not None else (5.0, 0.4, 3.0, 0.6)
BETA = float(env("BETA", b0)); GAM = float(env("GAMMA", g0)); C0 = float(env("C0", c00)); SDC = float(env("SDC", sd0))
say(f"{DATA} mode {MODE} beta {BETA:.2f} gamma {GAM:.2f} c0 {C0:.2f} sd {SDC:.2f}")

o = np.argsort(T["r_ev"], kind="stable"); cand = T["r_item"][o].reshape(-1, 10).astype(np.int64)
yev = T["r_click"][o].reshape(-1, 10); eu = T["e_user"].astype(np.int64); ets = T["e_ts"]; nE = len(ets)
h_ev = np.repeat(np.arange(nE), np.diff(T["h_off"]))
hk = np.unique(h_ev.astype(np.int64) * NI + T["h_item"])
rep = np.isin(np.arange(nE)[:, None].astype(np.int64) * NI + cand, hk).astype(np.float32)
has = yev.max(1) > 0; tgt = np.where(has, yev.argmax(1), 10)
hu = np.r_[eu[h_ev], E["e_user"][np.repeat(np.arange(len(E["e_ts"])), np.diff(E["h_off"]))]]
hi = np.r_[T["h_item"], E["h_item"]]; hts = np.r_[T["h_ts"], E["h_ts"]]
key = np.unique((hu.astype(np.int64) * NI + hi) * 2 ** 21 + (hts - hts.min()) // 60)
L_u = (key // 2 ** 21) // NI; L_i = (key // 2 ** 21) % NI; L_ts = (key % 2 ** 21) * 60 + hts.min()
pre = np.flatnonzero(ets < c)
vev = np.flatnonzero((ets >= c) & (ets < T0 + 7 * DAY)); _, fi = np.unique(eu[vev], return_index=True); vev = vev[fi]
wm = L_ts < T0; w_u, w_i = L_u[wm], L_i[wm]
imp = np.bincount(np.r_[T["r_item"], E["r_item"]], minlength=NI).astype(np.float64)
w_c = np.c_[w_i, rng.choice(NI, size=(len(w_i), 9), p=imp / imp.sum())]
pl = L_ts < c
sk = yev[pre] == 0; su = np.repeat(eu[pre], 10).reshape(-1, 10)[sk]; si = cand[pre][sk]
ncl = np.bincount(L_u[pl], minlength=NU)[:, None]; nsk = np.bincount(su, minlength=NU)[:, None]

if env("INIT", "ft") == "sphfit" and os.path.exists(f"{DATA}/sphfit_c{c}_k14_prod.npy"):
    V = unit(np.load(f"{DATA}/sphfit_c{c}_k14_prod.npy")).astype(np.float32)
else:
    Vf = np.load(f"{DATA}/ft_c{c}_k14_r0.4_c0.35_e8.npz")["V"]; Vc = Vf - Vf.mean(0)
    V = unit(Vc @ np.linalg.svd(Vc, full_matrices=False)[2][:8].T).astype(np.float32)


def cos_truth(Vx):
    if truth is None:
        return float("nan")
    Vt = truth["V"]; w = np.sqrt(imp)[:, None]
    Uo, _, Wt = np.linalg.svd((Vx * w).T @ (Vt * w)); R = Uo @ Wt   # Procrustes: Vx @ R ~ Vt
    return float((unit(Vx @ R) * Vt).sum(1).mean())


def log_cd(k):
    k = np.maximum(k, 1e-6); return (D / 2 - 1) * np.log(k) - (np.log(ive(D / 2 - 1, k)) + k)


def vmf_sample(mu, k, n):
    B = len(mu); k = np.maximum(k, 1e-6)
    bb = (-2 * k + np.sqrt(4 * k * k + (D - 1) ** 2)) / (D - 1); x0 = (1 - bb) / (1 + bb); cc = k * x0 + (D - 1) * np.log(1 - x0 * x0)
    w = np.empty((n, B)); todo = np.ones((n, B), bool)
    while todo.any():
        zb = rng.beta((D - 1) / 2, (D - 1) / 2, (n, B)); ub = rng.random((n, B))
        ww = (1 - (1 + bb) * zb) / (1 - (1 - bb) * zb)
        acc = k * ww + (D - 1) * np.log(1 - x0 * ww) - cc >= np.log(ub)
        tk = acc & todo; w[tk] = ww[tk]; todo &= ~acc
    g = rng.standard_normal((n, B, D)); g -= (g * mu[None]).sum(-1, keepdims=True) * mu[None]
    g /= np.linalg.norm(g, axis=-1, keepdims=True) + 1e-9
    return (w[..., None] * mu[None] + np.sqrt(np.maximum(1 - w * w, 0))[..., None] * g).astype(np.float32)


ev_sorted = pre[np.argsort(eu[pre], kind="stable")]
u_of_ev = eu[ev_sorted]; ev_start = np.searchsorted(u_of_ev, np.arange(NU + 1))
w_ord = np.argsort(w_u, kind="stable"); wu_sorted = w_u[w_ord]; wi_sorted = w_i[w_ord]
w_start = np.searchsorted(wu_sorted, np.arange(NU + 1))


def estep(V, Vt_all=None):
    """IS posterior for every user -> K draws (K, NU, 8), c draws (K, NU), val predictive (nv, 10)."""
    Qa = np.zeros((NU, 8)); np.add.at(Qa, L_u[pl], V[L_i[pl]])
    Qb = np.zeros((NU, 8)); np.add.at(Qb, su, V[si])
    Ur = Qa / np.maximum(ncl, 1) - 0.8 * (nsk / (nsk + 50)) * Qb / np.maximum(nsk, 1)
    kap = np.linalg.norm(BETA * (Qa - 0.1 * Qb), axis=1)
    mu = unit(np.where(np.linalg.norm(Ur, axis=1, keepdims=True) > 1e-9, Ur, rng.standard_normal((NU, 8))))
    kp = np.where(ncl[:, 0] + nsk[:, 0] > 0, KSC * kap, 0.0)
    Ud = np.zeros((K, NU, 8), np.float32); Cd = np.zeros((K, NU), np.float32)
    if LOO:
        global US_all, CS_all, LW_all, LLE
        US_all = np.zeros((S, NU, 8), np.float32); CS_all = np.zeros((S, NU), np.float32)
        LW_all = np.zeros((S, NU), np.float32); LLE = np.zeros((S, nE), np.float32)
    pv = np.zeros((len(vev), 10)); uv = eu[vev]; vpos = -np.ones(NU, np.int64); vpos[uv] = np.arange(len(vev))
    Vt = torch.as_tensor(V); CH = 3000
    for s0 in range(0, NU, CH):
        us = np.arange(s0, min(s0 + CH, NU)); B = len(us)
        Us = vmf_sample(mu[us], kp[us], S); cs = (C0 + SDC * rng.standard_normal((S, B))).astype(np.float32)
        lq = np.where(kp[us][None] > 1e-6, log_cd(kp[us])[None] + kp[us][None] * np.einsum("sbd,bd->sb", Us, mu[us]), 0.0)
        Ut = torch.as_tensor(Us); ct = torch.as_tensor(cs)
        ee = ev_sorted[ev_start[us[0]]:ev_start[us[-1] + 1]]; ll = torch.zeros(S, B, dtype=torch.float64)
        for e0 in range(0, len(ee), 15000):
            e_ = ee[e0:e0 + 15000]; bl = torch.as_tensor(eu[e_] - s0)
            z = BETA * torch.einsum("sbd,bkd->sbk", Ut[:, bl], Vt[torch.as_tensor(cand[e_])]) + GAM * torch.as_tensor(rep[e_])[None]
            z = torch.cat([z, ct[:, bl][..., None]], 2)
            lz = torch.gather(z, 2, torch.as_tensor(tgt[e_])[None, :, None].expand(S, -1, 1))[..., 0] - torch.logsumexp(z, 2)
            ll.index_add_(1, bl, lz.double())
            if LOO:
                LLE[:, e_] = lz.numpy()
        wsl = slice(w_start[us[0]], w_start[us[-1] + 1])
        if wsl.stop > wsl.start:
            bl = torch.as_tensor(wu_sorted[wsl] - s0)
            lw = BETA * torch.einsum("sbd,bd->sb", Ut[:, bl], Vt[torch.as_tensor(wi_sorted[wsl])])
            ll.index_add_(1, bl, lw.double())
        lw_ = ll.numpy() - lq; lw_ -= lw_.max(0, keepdims=True); w = np.exp(lw_); w /= w.sum(0, keepdims=True)
        if LOO:
            US_all[:, us] = Us; CS_all[:, us] = cs; LW_all[:, us] = lw_
        cw = np.cumsum(w, 0); r = rng.random((K, B)); idx = np.minimum((cw[None] < r[:, None]).sum(1), S - 1)
        Ud[:, us] = np.take_along_axis(Us, idx[..., None], 0); Cd[:, us] = np.take_along_axis(cs, idx, 0)
        vm = vpos[us]; ok = vm >= 0
        if ok.any():
            vi = vm[ok]; bl = np.flatnonzero(ok)
            z = BETA * np.einsum("sbd,bkd->sbk", Us[:, bl], V[cand[vev[vi]]]) + GAM * rep[vev[vi]][None]
            cc_ = cs[:, bl]; mx = np.maximum(z.max(2), cc_); ez = np.exp(z - mx[..., None])
            p = ez / (ez.sum(2) + np.exp(cc_ - mx))[..., None]
            pv[vi] = (w[:, bl][..., None] * p).sum(0)
    return Ud, Cd, pv


def score(pk, tag):
    yy = yev[vev]; hv = yy.max(1) > 0; s = np.log(pk + 1e-12); sc = s[hv][yy[hv] == 1][:, None]
    win = (((s[hv] < sc).sum(1) + 0.5 * ((s[hv] == sc).sum(1) - 1)) / 9).mean()
    say(f"{tag:24s} global {AUC(yy.ravel(), pk.ravel()):.5f} within {win:.4f} event {AUC(hv, pk.sum(1)):.4f}  cosV {cos_truth(V):.4f}")


def loo_draws(V):
    """Per logged event (and warm click): K draws of (u, c) from the user's posterior WITHOUT that observation."""
    out_u = np.zeros((K, nE, 8), np.float32); out_c = np.zeros((K, nE), np.float32)
    for e0 in range(0, len(pre), 50000):
        e_ = pre[e0:e0 + 50000]; uu = eu[e_]
        lw = LW_all[:, uu] - LLE[:, e_]; lw -= lw.max(0, keepdims=True); w = np.exp(lw); w /= w.sum(0, keepdims=True)
        cw = np.cumsum(w, 0); r = rng.random((K, len(e_)))
        idx = np.minimum((cw[None] < r[:, None]).sum(1), S - 1)
        out_u[:, e_] = US_all[idx, uu[None]]; out_c[:, e_] = CS_all[idx, uu[None]]
    wd = np.zeros((K, len(w_u), 8), np.float32)
    for w0 in range(0, len(w_u), 50000):
        sl = slice(w0, w0 + 50000); uu = w_u[sl]
        lw = LW_all[:, uu] - BETA * np.einsum("sbd,bd->sb", US_all[:, uu], V[w_i[sl]])
        lw -= lw.max(0, keepdims=True); w = np.exp(lw); w /= w.sum(0, keepdims=True)
        cw = np.cumsum(w, 0); r = rng.random((K, len(uu))); idx = np.minimum((cw[None] < r[:, None]).sum(1), S - 1)
        wd[:, sl] = US_all[idx, uu[None]]
    return out_u, out_c, wd


def mstep(V, Ud, Cd):
    Vp = torch.nn.Parameter(torch.as_tensor(V.copy())); opt = torch.optim.Adam([Vp], lr=LR)
    Ud_t = torch.as_tensor(Ud); Cd_t = torch.as_tensor(Cd)
    if LOO:
        global EU_t, EC_t, WD_t
        a, b_, cw_ = loo_draws(V); EU_t, EC_t, WD_t = torch.as_tensor(a), torch.as_tensor(b_), torch.as_tensor(cw_)
    C_t, R_t, Y_t = torch.as_tensor(cand), torch.as_tensor(rep), torch.as_tensor(tgt)
    nT, nW = len(pre), len(w_u); bs = 20000; steps = int(np.ceil(nT / bs)); bw = int(np.ceil(nW / steps))
    for ep in range(MEP):
        pe = rng.permutation(pre); pw = rng.permutation(nW); tot = 0.0
        for s in range(steps):
            e = torch.as_tensor(pe[s * bs:(s + 1) * bs]); u = torch.as_tensor(eu)[e]; k = torch.randint(0, K, (len(e),))
            if LOO:
                uq, cq = EU_t[k, e], EC_t[k, e]
            else:
                uq, cq = Ud_t[k, u], Cd_t[k, u]
            z = BETA * torch.einsum("bd,bkd->bk", uq, Vp[C_t[e]]) + GAM * R_t[e]
            z = torch.cat([z, cq[:, None]], 1)
            loss = torch.nn.functional.cross_entropy(z, Y_t[e])
            if WARM_W > 0:
                wi = torch.as_tensor(pw[s * bw:(s + 1) * bw]); kw = torch.randint(0, K, (len(wi),))
                uw = WD_t[kw, wi] if LOO else Ud_t[kw, torch.as_tensor(w_u)[wi]]
                zw = BETA * torch.einsum("bd,bkd->bk", uw, Vp[torch.as_tensor(w_c)[wi]])
                loss = loss + WARM_W * (nW / nT) * torch.nn.functional.cross_entropy(zw, torch.zeros(len(wi), dtype=torch.long))
            opt.zero_grad(); loss.backward(); opt.step()
            with torch.no_grad():
                Vp /= Vp.norm(dim=1, keepdim=True).clamp(min=1e-9)
            tot += float(loss.detach())
        say(f"   m-step epoch {ep + 1}: loss {tot / steps:.4f}  cosV {cos_truth(Vp.detach().numpy()):.4f}")
    return Vp.detach().numpy()


say(f"init cosV {cos_truth(V):.4f}")
if MODE == "trueU":
    Ud = np.repeat(truth["U"][None].astype(np.float32), K, 0); Cd = np.repeat(truth["cu"][None].astype(np.float32), K, 0)
    V = mstep(V, Ud, Cd); _, _, pv = estep(V); score(pv, "V | true U, IS users")
else:
    for it in range(ITERS):
        Ud, Cd, pv = estep(V); score(pv, f"iter {it} (IS on current V)")
        V = mstep(V, Ud, Cd)
    _, _, pv = estep(V); score(pv, f"final")
if env("OUT"):
    np.save(f"{DATA}/r5b_em_{env('OUT')}.npy", V); np.save(f"{DATA}/r5b_em_{env('OUT')}_pv.npy", pv)
    np.save(f"{DATA}/r5b_em_{env('OUT')}_vrows.npy", o.reshape(-1, 10)[vev])
