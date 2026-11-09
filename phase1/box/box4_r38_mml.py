#!/usr/bin/env python3
"""box4 R38: MARGINAL-ML item vectors on the twin (users integrated out), step 1 of the backlog item.
Run from box4's twin worktree (../box4_r23 = loop-magpie@4dee7b0 with work_c4/twin3 built by R23):
  objective  sum_u log  int prod_{events of u} MNL(u, V) dpi(u),  pi = uniform on S^7
  integral   importance sampling, S vMF(mu_u, kappa_u) proposals per user (Wood 1994 sampler, vectorised), mu_u = Rocchio direction
             of the user's clicks under the CURRENT V (re-centred every epoch: adaptive IS, weights stay exact), exact log weights
             log pi(u_s) - log q(u_s) from the vMF normaliser; ESS reported.
  data       = R23b arm A: logged slates < C4 (11-way, outside c0 + c1 logit(no-click rate)), repeat flag, twin warm-up forced choices;
             beta, gamma, c0, c1 estimated by ML at the sphfit/Rocchio init (magpie's PARAMS=est code); no exposure term.
  V          free 8-D vectors, unit-normalised in the forward pass, Adam on the negative marginal log-likelihood, user batches.
  report     item cos-to-truth by click bins (1-10 / 11-30 / 31+, magpie's least-squares gauge on items >= 31 clicks) per epoch,
             vs the twin sphfit init. Kill switch (Marsellus): must beat the init by >= +0.005 in the rare bins to be worth an
             R25 twin analogue.
  S=128 EPOCHS=12 LR=0.01 KS=2.0 NT=32 [TWIN=<twin dir> VINIT=<init .npy> OUT=<out .npy>] python /path/box/box4_r38_mml.py  (cwd = ../box4_r23)
"""
import json
import os
import time

import numpy as np
import torch
from scipy.optimize import minimize
from scipy.special import gammaln, ive

t0 = time.time(); log = lambda *a: print(f'[{time.time() - t0:5.0f}s]', *a, flush=True)
unit = lambda X: X / (np.linalg.norm(X, axis=-1, keepdims=True) + 1e-12)
S = int(os.environ.get('S', 128)); EPOCHS = int(os.environ.get('EPOCHS', 12)); LR = float(os.environ.get('LR', 0.01))
KS = float(os.environ.get('KS', 2.0)); UB = int(os.environ.get('UB', 3000)); NT = int(os.environ.get('NT', 32))
torch.set_num_threads(NT); torch.manual_seed(0); rng = np.random.default_rng(0)
C4 = 1737676800; D = 8
D_ = os.environ.get('TWIN', 'work_c4/twin3'); T = np.load(f'{D_}/train.npz'); Z = np.load(f'{D_}/twin.npz'); TR = np.load(f'{D_}/truth.npz')
eu = T['e_user'].astype(np.int64); ets = T['e_ts']; NU = int(eu.max()) + 1; NI = int(TR['V'].shape[0])
C = T['r_item'].reshape(-1, 10).astype(np.int64); Y = T['r_click'].reshape(-1, 10).astype(bool)
pre = np.flatnonzero(ets < C4); Cp, Yp, Up = C[pre], Y[pre], eu[pre]; Rp = Z['rep'][pre].astype(np.float32)
Wu, Wts, wclk, Cw = Z['Wu'].astype(np.int64), Z['Wts'], Z['wclk'].astype(np.int64), Z['Cw'].astype(np.int64)
wo = np.lexsort((Wts, Wu)); Wu, wclk, Cw = Wu[wo], wclk[wo], Cw[wo]
first = np.r_[0, np.flatnonzero(Wu[1:] != Wu[:-1]) + 1]; cntw = np.diff(np.r_[first, len(Wu)])
start = np.repeat(first, cntw); pos = np.arange(len(Wu)) - start; other = start + (pos + 1) % np.maximum(np.repeat(cntw, cntw), 1)
comp = Cw[other]; comp = np.where(comp == wclk[:, None], Cw[(other + 1 - start) % np.maximum(np.repeat(cntw, cntw), 1) + start], comp)
Cwm = np.c_[wclk, comp[:, :9]]
V0 = unit(np.load(os.environ.get('VINIT', f'{D_}/sphfit_c{C4}_k14_lw.npy')).astype(np.float64))
key = np.unique(np.r_[np.repeat(Up, 10)[Yp.ravel()] * NI + Cp[Yp], Wu * NI + wclk])
def rocchio(V):
    U = np.zeros((NU, D)); np.add.at(U, key // NI, V[key % NI]); n = np.linalg.norm(U, axis=1)
    U = U / np.maximum(n, 1e-12)[:, None]; U[n < 1e-9] = unit(rng.standard_normal((int((n < 1e-9).sum()), D))); return U
U0 = rocchio(V0)
# est params (magpie's PARAMS=est)
_n = np.bincount(Up, minlength=NU).astype(float); _k = np.bincount(Up, weights=~Yp.any(1), minlength=NU)
_r0 = _k.sum() / _n.sum(); _rt = (_k + 5 * _r0) / (_n + 5); chat = np.log(_rt / (1 - _rt))
F0 = np.einsum('nd,nkd->nk', U0[Up], V0[Cp]); yo = (~Yp.any(1)).astype(float)
def nll_(th):
    z = th[0] * F0 + th[1] * Rp; z0 = th[2] + th[3] * chat[Up]; m = np.maximum(z.max(1), z0)
    return -((z * Yp).sum(1) + z0 * yo - (m + np.log(np.exp(z - m[:, None]).sum(1) + np.exp(z0 - m)))).mean()
th = minimize(nll_, np.array([5.0, 0.3, 1.0, 1.0]), method='L-BFGS-B').x
beta, gamma = float(th[0]), float(th[1]); cu = (th[2] + th[3] * chat).astype(np.float32)
log(f'twin: events < C4 {len(pre):,}, warm choices {len(Wu):,}, users {NU:,}, items {NI:,}; est beta {beta:.3f} gamma {gamma:.3f} '
    f'c0 {th[2]:.3f} c1 {th[3]:.3f} (true beta {json.loads(str(TR["params"]))["beta"]:.3f})')
# per-user event lists (sorted by user) and proposal concentrations
so = np.argsort(Up, kind='stable'); wsrt = np.argsort(Wu, kind='stable')
ue_off = np.r_[0, np.cumsum(np.bincount(Up, minlength=NU))]; uw_off = np.r_[0, np.cumsum(np.bincount(Wu, minlength=NU))]
nev = np.bincount(Up, minlength=NU) + np.bincount(Wu, minlength=NU)
kap = np.clip(KS * nev, 4.0, 400.0)                                   # proposal concentration per user
LOG_AREA = np.log(2) + (D / 2) * np.log(np.pi) - gammaln(D / 2)      # log area of S^7
def log_cvmf(k):  # log normaliser of vMF on S^{D-1}
    nu = D / 2 - 1; return nu * np.log(k) - (D / 2) * np.log(2 * np.pi) - (np.log(ive(nu, k)) + k)
def vmf_sample(mu, k, s):  # Wood 1994, vectorised: mu (b, D), k (b,) -> (b, s, D)
    b = len(mu); p = D; kk = np.repeat(k, s)
    bb = (-2 * kk + np.sqrt(4 * kk ** 2 + (p - 1) ** 2)) / (p - 1); x0 = (1 - bb) / (1 + bb); c = kk * x0 + (p - 1) * np.log(1 - x0 ** 2)
    w = np.empty(b * s); todo = np.arange(b * s)
    while len(todo):
        z = rng.beta((p - 1) / 2, (p - 1) / 2, len(todo)); ww = (1 - (1 + bb[todo]) * z) / (1 - (1 - bb[todo]) * z)
        ok = kk[todo] * ww + (p - 1) * np.log(1 - x0[todo] * ww) - c[todo] >= np.log(rng.random(len(todo)))
        w[todo[ok]] = ww[ok]; todo = todo[~ok]
    m = np.repeat(mu, s, 0); g = rng.standard_normal((b * s, p)); g -= (g * m).sum(1, keepdims=True) * m; g = unit(g)
    return (w[:, None] * m + np.sqrt(np.clip(1 - w ** 2, 0, None))[:, None] * g).reshape(b, s, p)
Vt = TR['V']; nclk = np.bincount(key % NI, minlength=NI)
def cosr(Vm):  # magpie's gauge: LS map onto the truth on items >= 31 clicks, cos by click bins
    g_ = nclk >= 31; A_ = np.linalg.lstsq(unit(Vm)[g_], Vt[g_], rcond=None)[0]; c = (unit(unit(Vm) @ A_) * Vt).sum(1)
    return ' '.join(f'{c[(nclk >= a) & (nclk <= b)].mean():.4f}' for a, b in ((1, 10), (11, 30), (31, 10**9)))
log(f'init (twin sphfit) item cos-to-truth 1-10 / 11-30 / 31+: {cosr(V0)}')
tt = torch.as_tensor
XV = tt(V0.astype(np.float32)).clone().requires_grad_(); opt = torch.optim.Adam([XV], lr=LR)
Cp_t, Yp_t, Rp_t = tt(Cp), tt(np.c_[Yp, ~Yp.any(1)].astype(np.float32)), tt(Rp); cu_t = tt(cu); Cw_t = tt(Cwm)
users = np.flatnonzero(nev > 0)
for ep in range(EPOCHS):
    Vcur = unit(XV.detach().numpy().astype(np.float64)); mu = rocchio(Vcur); perm = rng.permutation(users)
    tot, ess_all = 0.0, []
    for b0 in range(0, len(perm), UB):
        bu = np.sort(perm[b0:b0 + UB]); us = vmf_sample(mu[bu], kap[bu], S)                       # (b, S, D)
        logq = log_cvmf(kap[bu])[:, None] + kap[bu][:, None] * np.einsum('bsd,bd->bs', us, mu[bu])
        logw = -LOG_AREA - logq                                                                   # prior / proposal
        loc = np.full(NU, -1); loc[bu] = np.arange(len(bu))
        ei = np.concatenate([so[ue_off[u]:ue_off[u + 1]] for u in bu]); wi = np.concatenate([wsrt[uw_off[u]:uw_off[u + 1]] for u in bu])
        V = XV / XV.norm(dim=1, keepdim=True); Us = tt(us.astype(np.float32))
        le = tt(loc[Up[ei]]); z = beta * torch.einsum('esd,ekd->esk', Us[le], V[Cp_t[ei]]) + gamma * Rp_t[ei][:, None, :]
        z = torch.cat([z, cu_t[tt(Up[ei])][:, None, None].expand(-1, S, 1)], 2)
        lle = (torch.log_softmax(z, 2) * Yp_t[ei][:, None, :]).sum(2)                             # (E, S)
        lw = tt(loc[Wu[wi]]); zw = beta * torch.einsum('wsd,wkd->wsk', Us[lw], V[Cw_t[wi]])
        llw = torch.log_softmax(zw, 2)[:, :, 0]                                                    # (W, S)
        L = torch.zeros(len(bu), S).index_add(0, le, lle).index_add(0, lw, llw)                    # (b, S)
        a = L + tt(logw.astype(np.float32)); lm = torch.logsumexp(a, 1) - np.log(S)
        loss = -lm.sum() / len(users); opt.zero_grad(); loss.backward(); opt.step()
        with torch.no_grad():
            wn = torch.softmax(a, 1); ess_all.append((1.0 / (wn ** 2).sum(1)).numpy())
        tot += float(lm.sum())
    ess = np.concatenate(ess_all)
    log(f'epoch {ep + 1}: marginal loglik {tot:.1f} | ESS median {np.median(ess):.1f} p10 {np.percentile(ess, 10):.1f} | '
        f'item cos-to-truth {cosr(XV.detach().numpy().astype(np.float64))}')
Vf = unit(XV.detach().numpy().astype(np.float64)); np.save(os.environ.get('OUT', 'work_c5/r38_mml_V.npy'), Vf.astype(np.float32))
log(f'FINAL MML vs init 1-10 / 11-30 / 31+: {cosr(Vf)}  vs  {cosr(V0)}')
