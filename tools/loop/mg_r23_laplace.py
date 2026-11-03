# R23c BLOCK-LAPLACE posterior predictive (cheap alternative to Langevin), twin v3, nothing from the truth.
# Point: sphfit V (twin) + Rocchio users; beta, gamma, outside c0 + c1 * logit(user no-click rate) by ML on events < C4
# (as mg_r23_langevin PARAMS=est). Per row, the 8x8 Fisher of the 11-way MNL log-likelihood (events < C4 + warm-up
# pseudo-choices with companions from another of the user's warm slates):
#   user u:  H_u = beta^2 * sum_events (sum_k p_k v_k v_k^T - m m^T),  m = sum_k p_k v_k  (k over slate items)
#   item i:  H_i = beta^2 * sum_events p_i (1 - p_i) u u^T  (block-diagonal approximation)
# + prior kappa0 * I, restricted to the tangent plane of S^7 at the point. Draws: x = unit(point + T^0.5 * L xi),
# L L^T = (P H P + eps)^-1 on the tangent plane. S draws per row, saved as work_c5/r23_laplace_T<T>.npz (U, V stacks).
import os, sys, json, time, numpy as np
sys.path.insert(0, 'tools/loop')
from mg_c4_twin3_common import C4, NU, NI, unit, user_sum
from scipy.optimize import minimize
t0 = time.time()
def log(*a): print(f'[{time.time() - t0:5.0f}s]', *a, flush=True)
S_ = int(os.environ.get('NDRAW', 100)); TEMP = float(os.environ.get('PTEMP', 1.0)); K0 = float(os.environ.get('KAPPA0', 1.0))
D_ = 'work_c4/twin3'; T = np.load(f'{D_}/train.npz'); Z = np.load(f'{D_}/twin.npz')
eu = T['e_user'].astype(np.int64); ets = T['e_ts']
C = T['r_item'].reshape(-1, 10).astype(np.int64); Y = T['r_click'].reshape(-1, 10).astype(bool)
pre = np.flatnonzero(ets < C4); Cp, Yp, Up = C[pre], Y[pre], eu[pre]; Rp = Z['rep'][pre].astype(np.float64)
Wu, Wts, wclk, Cw = Z['Wu'].astype(np.int64), Z['Wts'], Z['wclk'].astype(np.int64), Z['Cw'].astype(np.int64)
wo = np.lexsort((Wts, Wu)); Wu, wclk, Cw = Wu[wo], wclk[wo], Cw[wo]
first = np.r_[0, np.flatnonzero(Wu[1:] != Wu[:-1]) + 1]; cntw = np.diff(np.r_[first, len(Wu)])
start = np.repeat(first, cntw); pos = np.arange(len(Wu)) - start; other = start + (pos + 1) % np.maximum(np.repeat(cntw, cntw), 1)
Cwm = np.c_[wclk, Cw[other][:, :9]]
V0 = unit(np.load(f'{D_}/sphfit_c{C4}_k14_lw.npy').astype(np.float64))
key = np.unique(np.r_[np.repeat(Up, 10)[Yp.ravel()] * NI + Cp[Yp], Wu * NI + wclk]); U0 = unit(user_sum(key // NI, key % NI, V0))
bad = np.linalg.norm(U0, axis=1) < 0.5; U0[bad] = unit(np.random.default_rng(0).standard_normal((bad.sum(), 8)))
_n = np.bincount(Up, minlength=NU).astype(float); _k = np.bincount(Up, weights=~Yp.any(1), minlength=NU)
_r0 = _k.sum() / _n.sum(); _rt = (_k + 5 * _r0) / (_n + 5); chat = np.log(_rt / (1 - _rt))
F0 = np.einsum('nd,nkd->nk', U0[Up], V0[Cp]); yo = (~Yp.any(1)).astype(float)
def nll_(th):
    z = th[0] * F0 + th[1] * Rp; z0 = th[2] + th[3] * chat[Up]; m = np.maximum(z.max(1), z0)
    return -((z * Yp).sum(1) + z0 * yo - (m + np.log(np.exp(z - m[:, None]).sum(1) + np.exp(z0 - m)))).mean()
th = minimize(nll_, np.array([5.0, 0.3, 1.0, 1.0]), method='L-BFGS-B').x; beta = th[0]
log(f'est params beta {th[0]:.3f} gamma {th[1]:.3f} c0 {th[2]:.3f} c1 {th[3]:.3f}')
HU = np.zeros((NU, 8, 8)); HV = np.zeros((NI, 8, 8))
def accum(users, cand, z0):
    for s in range(0, len(users), 50000):
        u, c = users[s:s + 50000], cand[s:s + 50000]; vk = V0[c]; uu = U0[u]
        z = beta * np.einsum('nd,nkd->nk', uu, vk) + (th[1] * Rp[s:s + 50000] if z0 is not None else 0)
        zz = z if z0 is None else np.c_[z, z0[s:s + 50000]]
        zz = zz - zz.max(1, keepdims=True); p = np.exp(zz); p /= p.sum(1, keepdims=True); p = p[:, :10]
        m = np.einsum('nk,nkd->nd', p, vk)
        Hu = beta ** 2 * (np.einsum('nk,nkd,nke->nde', p, vk, vk) - np.einsum('nd,ne->nde', m, m))
        np.add.at(HU, u, Hu)
        w = beta ** 2 * p * (1 - p); np.add.at(HV, c.ravel(), (w.ravel()[:, None, None] * np.einsum('nd,ne->nde', uu, uu).repeat(10, 0)))
accum(Up, Cp, th[2] + th[3] * chat[Up]); log('Fisher: logged events done')
accum(Wu, Cwm, None); log('Fisher: warm-up choices done')
rng = np.random.default_rng(1)
def draws(Pt, H, n):
    out = np.empty((S_, len(Pt), 8), np.float16)
    for s in range(0, len(Pt), 20000):
        x = Pt[s:s + 20000]; Pm = np.eye(8)[None] - np.einsum('nd,ne->nde', x, x)
        Ht = Pm @ (H[s:s + 20000] + K0 * np.eye(8)[None]) @ Pm + np.einsum('nd,ne->nde', x, x)   # unit eigen on the normal direction
        w, Q = np.linalg.eigh(Ht); L = Q / np.sqrt(np.maximum(w, 1e-6))[:, None, :]
        for d in range(S_):
            xi = np.einsum('nde,ne->nd', L, rng.standard_normal((len(x), 8)))
            xi -= (xi * x).sum(1, keepdims=True) * x
            out[d, s:s + 20000] = unit(x + np.sqrt(TEMP) * xi).astype(np.float16)
    return out
SU = draws(U0, HU, NU); SV = draws(V0, HV, NI)
sdU = np.sqrt(np.trace(np.linalg.inv(HU[:2000] + K0 * np.eye(8)), axis1=1, axis2=2)).mean()
log(f'draws done; typical user angular sd {sdU:.3f}; mean cos(draw, point) users {float((SU[0].astype(float) * U0).sum(1).mean()):.3f} items {float((SV[0].astype(float) * V0).sum(1).mean()):.3f}')
np.savez(f'work_c5/r23_laplace_T{TEMP:g}.npz', U=SU, V=SV); log(f'saved work_c5/r23_laplace_T{TEMP:g}.npz')
