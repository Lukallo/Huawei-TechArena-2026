#!/usr/bin/env python3
"""Round 5b, H-B: exact Bayesian posterior predictive for the USER (and c_u), by importance sampling on S^7 x R.

Given item vectors V (true on a twin, or estimated), each user's posterior over (u, c_u) under the exact 11-way MNL
likelihood of their pre-cutoff logged events + warm-up clicks (linear term beta*u.v only: companions are unobserved),
uniform prior on the sphere, c_u ~ N(c0, sd^2). Proposal: vMF around the skip-aware Rocchio direction; c from prior.
Predictive for each val event = weighted mean over samples of the full 11-way softmax.
Compared with plug-in Rocchio and with the pipeline's vMF approximation (post), same V and parameters.

  VAL_DAY=4 DATA_DIR=data/twin_b5.75 VSRC=true python r5b_is.py
  VAL_DAY=4 DATA_DIR=data VSRC=sphfit python r5b_is.py
Env: VSRC true|ft|sphfit|<path.npy>, S samples, BETA/GAMMA/C0/SDC (default: truth params on twin, else fitted), KSC
"""
import os
import time

import numpy as np
import torch
from scipy.special import ive
from sklearn.metrics import roc_auc_score as AUC

t0 = time.time(); say = lambda *x: print(f"[{time.time() - t0:6.0f}s]", *x, flush=True)
env = os.environ.get
DATA = env("DATA_DIR", "data"); VD = int(env("VAL_DAY", 4)); VSRC = env("VSRC", "sphfit"); S = int(env("S", 256))
KSC = float(env("KSC", 0.5)); torch.set_num_threads(int(env("N_THREADS", 12))); rng = np.random.default_rng(0)
torch.manual_seed(0)
DAY, T0 = 86400, 1737331200; c = T0 + VD * DAY; D = 8
T = np.load(f"{DATA}/train.npz"); E = np.load(f"{DATA}/eval.npz"); NU, NI = 54456, 50000
truth = np.load(f"{DATA}/truth.npz") if os.path.exists(f"{DATA}/truth.npz") else None
unit = lambda A: A / (np.linalg.norm(A, axis=1, keepdims=True) + 1e-9)
if VSRC == "true":
    V = truth["V"].astype(np.float32)
elif VSRC == "ft":
    Vf = np.load(f"{DATA}/ft_c{c}_k14_r0.4_c0.35_e8.npz")["V"]; Vc = Vf - Vf.mean(0)
    V = unit(Vc @ np.linalg.svd(Vc, full_matrices=False)[2][:8].T).astype(np.float32)
elif VSRC == "sphfit":
    V = unit(np.load(f"{DATA}/sphfit_c{c}_k14_prod.npy")).astype(np.float32)
else:
    z = np.load(VSRC); V = unit(z["V"] if VSRC.endswith(".npz") else z).astype(np.float32)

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

# ---- parameters
if truth is not None and VSRC == "true":
    b0, g0, c00, sd0 = truth["params"]
else:
    b0, g0, c00, sd0 = 5.0, 0.4, 3.0, 0.6
BETA = float(env("BETA", b0)); GAM = float(env("GAMMA", g0)); C0 = float(env("C0", c00)); SDC = float(env("SDC", sd0))

# ---- Rocchio direction (all pre-cutoff clicks, skips) and pipeline-style vMF approx
pl = L_ts < c
Qa = np.zeros((NU, 8)); np.add.at(Qa, L_u[pl], V[L_i[pl]])
sk = yev[pre] == 0; su = np.repeat(eu[pre], 10).reshape(-1, 10)[sk]; si = cand[pre][sk]
Qb = np.zeros((NU, 8)); np.add.at(Qb, su, V[si])
ncl = np.bincount(L_u[pl], minlength=NU)[:, None]; nsk = np.bincount(su, minlength=NU)[:, None]
Ur = Qa / np.maximum(ncl, 1) - 0.8 * (nsk / (nsk + 50)) * Qb / np.maximum(nsk, 1)
Mk = BETA * (Qa - 0.1 * Qb); kap = np.linalg.norm(Mk, axis=1)


def evaluate(pk, tag):
    yy = yev[vev]; hv = yy.max(1) > 0; s = np.log(pk + 1e-12)
    sc = s[hv][yy[hv] == 1][:, None]
    win = (((s[hv] < sc).sum(1) + 0.5 * ((s[hv] == sc).sum(1) - 1)) / 9).mean()
    say(f"{tag:28s} global {AUC(yy.ravel(), pk.ravel()):.5f} within {win:.4f} event {AUC(hv, pk.sum(1)):.4f}")


def softmax11(z, cu):
    mx = np.maximum(z.max(1, keepdims=True), cu[:, None]); ez = np.exp(z - mx)
    return ez / (ez.sum(1, keepdims=True) + np.exp(cu[:, None] - mx))


Cv, Rv, uv = cand[vev], rep[vev], eu[vev]
# per-user c MAP under plug-in Rocchio (for the plug-in baseline)
zv = BETA * np.einsum("bd,bkd->bk", unit(Ur)[uv], V[Cv]) + GAM * Rv
evaluate(softmax11(zv, np.full(len(vev), C0)), "plug-in Rocchio, c0")
if truth is not None:
    zt = truth["params"][0] * np.einsum("bd,bkd->bk", truth["U"][uv], truth["V"][Cv]) + truth["params"][1] * Rv
    evaluate(softmax11(zt, truth["cu"][uv]), "TRUTH (U, V, c_u)")
    if VSRC == "true":
        say(f"cos(Rocchio, U) {(unit(Ur) * truth['U']).sum(1).mean():.4f}")


# ---- importance sampling
def vmf_sample(mu, k, n):
    """n draws per row of mu (B,8) with concentrations k (B,) -> (n, B, 8); Wood's algorithm."""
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


def log_cd(k):  # log normaliser of vMF in 8-D (up to a constant)
    k = np.maximum(k, 1e-6); return (D / 2 - 1) * np.log(k) - (np.log(ive(D / 2 - 1, k)) + k)


mu = unit(np.where(np.linalg.norm(Ur, axis=1, keepdims=True) > 1e-9, Ur, rng.standard_normal((NU, 8))))
kp = np.where(ncl[:, 0] + nsk[:, 0] > 0, KSC * kap, 0.0)
# users who appear in validation only
users = np.unique(uv); upos = -np.ones(NU, np.int64); upos[users] = np.arange(len(users))
ev_by_u = pre[np.isin(eu[pre], users)]
pk_is = np.zeros((len(vev), 10)); ess = np.zeros(len(users))
CH = 4000
ev_u_sorted = ev_by_u[np.argsort(eu[ev_by_u], kind="stable")]
w_sel = np.isin(w_u, users); wu_s, wi_s = w_u[w_sel], w_i[w_sel]
for s0 in range(0, len(users), CH):
    us = users[s0:s0 + CH]; B = len(us); lp = -np.ones(NU, np.int64); lp[us] = np.arange(B)
    Us = vmf_sample(mu[us], kp[us], S)                       # (S, B, 8)
    cs = (C0 + SDC * rng.standard_normal((S, B))).astype(np.float32)
    # log proposal (vMF part; c drawn from its prior so it cancels)
    lq = log_cd(kp[us])[None] + kp[us][None] * np.einsum("sbd,bd->sb", Us, mu[us])
    lq = np.where(kp[us][None] > 1e-6, lq, 0.0)
    ll = np.zeros((S, B))
    Ut = torch.as_tensor(Us); ct = torch.as_tensor(cs)
    evs = ev_u_sorted[np.isin(eu[ev_u_sorted], us)]
    for e0 in range(0, len(evs), 20000):
        ee = evs[e0:e0 + 20000]; bl = torch.as_tensor(lp[eu[ee]])
        z = BETA * torch.einsum("sbd,bkd->sbk", Ut[:, bl], torch.as_tensor(V[cand[ee]])) + GAM * torch.as_tensor(rep[ee])[None]
        z = torch.cat([z, ct[:, bl][..., None]], 2)
        lse = torch.logsumexp(z, 2); tz = torch.as_tensor(tgt[ee])
        lz = torch.gather(z, 2, tz[None, :, None].expand(S, -1, 1))[..., 0] - lse
        ll += np.stack([np.bincount(lp[eu[ee]], weights=lz[s].numpy(), minlength=B) for s in range(S)])
    wsel = np.isin(wu_s, us)
    if wsel.any():
        lw = BETA * np.einsum("sbd,bd->sb", Us[:, lp[wu_s[wsel]]], V[wi_s[wsel]])
        ll += np.stack([np.bincount(lp[wu_s[wsel]], weights=lw[s], minlength=B) for s in range(S)])
    lw_ = ll - lq; lw_ -= lw_.max(0, keepdims=True); w = np.exp(lw_); w /= w.sum(0, keepdims=True)
    ess[s0:s0 + B] = 1 / (w ** 2).sum(0)
    vm = np.flatnonzero(np.isin(uv, us)); bl = lp[uv[vm]]
    z = BETA * np.einsum("sbd,bkd->sbk", Us[:, bl], V[Cv[vm]]) + GAM * Rv[vm][None]
    cc_ = cs[:, bl]
    mx = np.maximum(z.max(2), cc_); ez = np.exp(z - mx[..., None]); p = ez / (ez.sum(2) + np.exp(cc_ - mx))[..., None]
    pk_is[vm] = (w[:, bl][..., None] * p).sum(0)
    say(f"users {s0 + B:,}/{len(users):,}")
say(f"ESS median {np.median(ess):.1f}, p10 {np.percentile(ess, 10):.1f}")
evaluate(pk_is, f"IS exact posterior (S={S})")
np.save(f"{DATA}/r5b_is_{VSRC if '/' not in VSRC else 'custom'}.npy", pk_is)
