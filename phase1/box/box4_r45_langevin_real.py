#!/usr/bin/env python3
"""box4 R45: REAL-DATA port of magpie's tools/loop/mg_r23_langevin.py (loop-magpie 4dee7b0), PARAMS=est only.
The sampler, the est-param ML fit and the sample format are magpie's, unchanged. Only data loading differs (no twin, no truth):
  * slates: data/train.npz events with e_ts < C4, rows sorted by event id (real rows are contiguous per event but not in id
    order), 10 candidates, 11-way with an outside option (c0 + c1 * logit(shrunk user no-click rate), fitted).
  * repeat flag: candidate in that event's own history (history entries are before the event by construction).
  * warm-up choices: history clicks with h_ts < C4 (train and eval histories), deduplicated on (user, item, minute), minus those
    that match a logged click of an event < C4 = production sphfit's 'slate-less clicks'; 9 companions drawn by pre-C4 impression
    rate (as sphfit; real data has no warm-up slates, which magpie's own header notes).
  * init: V0 = unit(R25 K24 day-4 sphere vectors, SPH_INIT path), U0 = Rocchio mean of the user's pre-C4 clicks.
  * logs: loglik and the posterior mean's cos to the init by item / user click bins (no truth on real data).
Leak: everything is < C4 (asserted); no event >= C4 enters.
  SPH_INIT=box/work/k24r25/sphfit_c1737676800_k24_r25gb1.npy BURN=1500 STEPS=6000 THIN=60 EPS0=0.1 NT=16 \
    OUTS=box/work/box4_r45/r45_real_c4.npz python box/box4_r45_langevin_real.py
"""
import os
import time

import numpy as np
import torch

t0 = time.time(); log = lambda *a: print(f'[{time.time() - t0:5.0f}s]', *a, flush=True)
unit = lambda X: X / (np.linalg.norm(X, axis=-1, keepdims=True) + 1e-9)
torch.set_num_threads(int(os.environ.get('NT', 16))); torch.manual_seed(0); rng = np.random.default_rng(0)
BURN = int(os.environ.get('BURN', 1500)); STEPS = int(os.environ.get('STEPS', 6000)); THIN = int(os.environ.get('THIN', 60))
EPS0 = float(os.environ.get('EPS0', 0.1)); NZ_ = float(os.environ.get('NOISE', 1))
OUTS = os.environ.get('OUTS', 'box/work/box4_r45/r45_real_c4.npz'); os.makedirs(os.path.dirname(OUTS), exist_ok=True)
C4 = int(os.environ.get('CUT', 1737676800)); NU, NI = 54456, 50000

T = np.load('data/train.npz'); E = np.load('data/eval.npz')
r_ev, r_item, r_click, eu, ets = T['r_ev'], T['r_item'], T['r_click'], T['e_user'].astype(np.int64), T['e_ts']
o = np.argsort(r_ev, kind='stable'); assert (np.bincount(r_ev) == 10).all()
C = r_item[o].reshape(-1, 10).astype(np.int64); Y = r_click[o].reshape(-1, 10).astype(bool)
assert (r_ev[o].reshape(-1, 10) == np.arange(len(ets))[:, None]).all()
pre = np.flatnonzero(ets < C4); Cp, Yp, Up = C[pre], Y[pre], eu[pre]
# repeat flag: candidate in the event's own history
ho = T['h_off']; hev = np.repeat(np.arange(len(ets)), np.diff(ho)); hk = np.unique(hev.astype(np.int64) * NI + T['h_item'])
Rp = np.isin(pre[:, None].astype(np.int64) * NI + Cp, hk).astype(np.float32)
# click log < C4: logged clicks of events < C4 + history entries < C4 (train + eval), deduped on (user, item, minute)
lu = [np.repeat(Up, 10)[Yp.ravel()]]; li = [Cp[Yp]]; lt = [np.repeat(ets[pre], 10)[Yp.ravel()]]
for Z in (T, E):
    hu = np.repeat(Z['e_user'].astype(np.int64), np.diff(Z['h_off'])); m = Z['h_ts'] < C4
    lu.append(hu[m]); li.append(Z['h_item'][m].astype(np.int64)); lt.append(Z['h_ts'][m])
lu, li, lt = np.concatenate(lu), np.concatenate(li), np.concatenate(lt)
assert lt.max() < C4
L = np.unique(np.stack([lu, li, lt // 60], 1), axis=0)
logged = np.unique((np.repeat(Up, 10)[Yp.ravel()] * NI + Cp[Yp]) * 100000 + (np.repeat(ets[pre], 10)[Yp.ravel()] // 60) % 100000)
lkey = (L[:, 0] * NI + L[:, 1]) * 100000 + L[:, 2] % 100000
wm = ~np.isin(lkey, logged); Wu, wclk = L[wm, 0], L[wm, 1]
imp = np.bincount(Cp.ravel(), minlength=NI).astype(np.float64)
Cwm = np.c_[wclk, rng.choice(NI, size=(len(wclk), 9), p=imp / imp.sum())]
log(f'events < C4 {len(pre):,} (has-click {Yp.any(1).mean():.4f}); repeat cand share {Rp.mean():.4f}; '
    f'click log {len(L):,}; warm-up (slate-less) choices {len(Wu):,}')
# init
V0 = unit(np.load(os.environ['SPH_INIT']).astype(np.float64)); assert V0.shape == (NI, 8), V0.shape
key = np.unique(L[:, 0] * NI + L[:, 1]); U0 = np.zeros((NU, 8)); np.add.at(U0, key // NI, V0[key % NI]); U0 = unit(U0)
bad = np.linalg.norm(U0, axis=1) < 0.5; U0[bad] = unit(rng.standard_normal((int(bad.sum()), 8)))
# est params (magpie's code)
from scipy.optimize import minimize
_n = np.bincount(Up, minlength=NU).astype(float); _k = np.bincount(Up, weights=~Yp.any(1), minlength=NU)
_r0 = _k.sum() / _n.sum(); _rt = (_k + 5 * _r0) / (_n + 5); chat = np.log(_rt / (1 - _rt))
F0 = np.einsum('nd,nkd->nk', U0[Up], V0[Cp]); yo = (~Yp.any(1)).astype(float)
def nll_(th):
    z = th[0] * F0 + th[1] * Rp; z0 = th[2] + th[3] * chat[Up]; m = np.maximum(z.max(1), z0)
    return -((z * Yp).sum(1) + z0 * yo - (m + np.log(np.exp(z - m[:, None]).sum(1) + np.exp(z0 - m)))).mean()
th = minimize(nll_, np.array([5.0, 0.3, 1.0, 1.0]), method='L-BFGS-B').x
beta, gamma = float(th[0]), float(th[1]); cu = (th[2] + th[3] * chat).astype(np.float32)
log(f'PARAMS=est (real): beta {beta:.3f} gamma {gamma:.3f} c0 {th[2]:.3f} c1 {th[3]:.3f}')
tt = lambda a: torch.as_tensor(a)
XU = tt((U0 * np.sqrt(8)).astype(np.float32)).requires_grad_(); XV = tt((V0 * np.sqrt(8)).astype(np.float32)).requires_grad_()
Cp_t, Yp_t, Up_t, Rp_t = tt(Cp), tt(Yp.astype(np.float32)), tt(Up), tt(Rp)
yo_t = tt((~Yp.any(1)).astype(np.float32)); cu_t = tt(cu); Wu_t, Cw_t = tt(Wu), tt(Cwm)
nU = np.bincount(Up, minlength=NU) + np.bincount(Wu, minlength=NU) + 1.0
nV = np.bincount(Cp.ravel(), minlength=NI) + np.bincount(Cwm.ravel(), minlength=NI) + 1.0
eU = tt((EPS0 / nU).astype(np.float32))[:, None]; eV = tt((EPS0 / nV).astype(np.float32))[:, None]
def logpost():
    u = XU / XU.norm(dim=1, keepdim=True); v = XV / XV.norm(dim=1, keepdim=True)
    z = beta * torch.einsum('nd,nkd->nk', u[Up_t], v[Cp_t]) + gamma * Rp_t
    zz = torch.cat([z, cu_t[Up_t][:, None]], 1); yy = torch.cat([Yp_t, yo_t[:, None]], 1)
    ll = (torch.log_softmax(zz, 1) * yy).sum()
    zw = beta * torch.einsum('nd,nkd->nk', u[Wu_t], v[Cw_t])
    ll = ll + torch.log_softmax(zw, 1)[:, 0].sum()
    return ll - 0.5 * ((XU ** 2).sum() + (XV ** 2).sum()), ll
nclk = np.bincount(key % NI, minlength=NI); nuc = np.bincount(key // NI, minlength=NU)
def drift(Vm, Um):   # cos to the init (no truth on real data): how far the chain / mean moved, by click bins
    c = (unit(Vm) * V0).sum(1); cu_ = (unit(Um) * U0).sum(1)
    return ' '.join(f'{c[(nclk >= a) & (nclk <= b)].mean():.4f}' for a, b in ((1, 10), (11, 30), (31, 10**9))) + ' | users ' + \
           ' '.join(f'{cu_[(nuc >= a) & (nuc <= b)].mean():.4f}' for a, b in ((1, 5), (6, 20), (21, 10**9)))
SU, SV = [], []; mU = np.zeros((NU, 8)); mV = np.zeros((NI, 8)); ns = 0
for it in range(BURN + STEPS):
    lp, ll = logpost(); gU, gV = torch.autograd.grad(lp, [XU, XV])
    with torch.no_grad():
        XU += eU * gU + NZ_ * torch.sqrt(2 * eU) * torch.randn_like(XU); XV += eV * gV + NZ_ * torch.sqrt(2 * eV) * torch.randn_like(XV)
    if it >= BURN:
        u = unit(XU.detach().numpy().astype(np.float64)); v = unit(XV.detach().numpy().astype(np.float64)); mU += u; mV += v; ns += 1
        if (it - BURN) % THIN == 0: SU.append(u.astype(np.float16)); SV.append(v.astype(np.float16))
    if it % 100 == 0 or it == BURN + STEPS - 1:
        cur = (unit(XV.detach().numpy().astype(np.float64)), unit(XU.detach().numpy().astype(np.float64)))
        log(f'it {it}: loglik {float(ll):.1f} | sample cos-to-init {drift(*cur)}' + (f' | mean cos-to-init {drift(mV, mU)}' if ns else ''))
mU_ = mU / ns; mV_ = mV / ns
mU_[~np.isfinite(mU_).all(1)] = 0; mV_[~np.isfinite(mV_).all(1)] = 0
np.savez(OUTS, U=np.stack(SU), V=np.stack(SV), mU=mU_.astype(np.float32), mV=mV_.astype(np.float32), beta=beta, gamma=gamma,
         c0=th[2], c1=th[3], cut=C4)
log(f'saved {len(SU)} samples -> {OUTS}; posterior-mean cos-to-init {drift(mV, mU)}')
