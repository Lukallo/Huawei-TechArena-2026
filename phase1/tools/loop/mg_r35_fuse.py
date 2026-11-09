# R35 precision-matrix fusion of R18g (v1) and the R25 sALS blend (v2 = unit(0.25 align(sALS16) + 0.75 align(l1PQ))) per item,
# on the R6 held-out NLL harness at CUT (env, default day 4). Users = Rocchio mean direction of v1 over clicks < CUT.
#   Lam1_i = sum over slates < CUT containing i of p_i (1 - p_i) u u^T   (MNL Fisher, p from beta u.v1 with outside c0;
#            beta, c0 from a quick ML fit)
#   Lam2_i = sum over i's click cells u u^T + WS * sum over i's skip cells u u^T   (signed-ALS Fisher in the aligned frame)
#   v = unit((Lam1 + r Lam2 + eps I)^-1 (Lam1 v1 + r Lam2 v2)), r on a grid; compared with R25's scalar 0.65 / 0.35.
#   CUT=... R18G=... SALS=... L1PQ=... python tools/loop/mg_r35_fuse.py
import os, sys, numpy as np
from scipy.optimize import minimize
sys.argv = sys.argv[:1]
src = open('tools/loop/mg_r8_eval.py', encoding='utf-8').read().split('V0 = g[\'V\']')[0]
exec(compile(src, 'mg_r8_eval_prefix', 'exec'))
NI_, NU_ = 50000, g['NU']; C_, Y_, eu_, pre_ = g['C'], g['Y'], g['eu'], g['pre']
_k = np.union1d(np.unique(g['hu'][g['ok']] * NI_ + g['hitem'][g['ok']]), np.unique(np.repeat(eu_[pre_], 10)[Y_[pre_].ravel()] * NI_ + C_[pre_][Y_[pre_]]))
gq = np.bincount(_k % NI_, minlength=NI_) >= 10
def L(p):
    if p.endswith('.npz'):
        z = np.load(p); return unit(z['V' if 'V' in z.files else 'Q'].astype(np.float64))
    return unit(np.load(p).astype(np.float64))
S1 = L(os.environ['R18G']); al = lambda Q: unit(Q @ np.linalg.lstsq(Q[gq], S1[gq], rcond=None)[0])
S2 = unit(0.25 * al(L(os.environ['SALS'])) + 0.75 * al(L(os.environ['L1PQ'])))
U = unit(user_sum(_k // NI_, _k % NI_, S1)) if 'user_sum' in dir() else None
from mg_c4_twin3_common import user_sum as _us
U = unit(_us(_k // NI_, _k % NI_, S1))
Cp, Yp, Up = C_[pre_], Y_[pre_], eu_[pre_]
F = np.einsum('nd,nkd->nk', U[Up], S1[Cp]); yo = (~Yp.any(1)).astype(float)
def nll(th):
    z = th[0] * F; z0 = th[1]; m = np.maximum(z.max(1), z0)
    return -((z * Yp).sum(1) + z0 * yo - (m + np.log(np.exp(z - m[:, None]).sum(1) + np.exp(z0 - m)))).mean()
th = minimize(nll, np.array([5.0, 1.0]), method='L-BFGS-B').x; log(f'R35 MNL fit beta {th[0]:.3f} c0 {th[1]:.3f}')
L1 = np.zeros((NI_, 8, 8)); L2 = np.zeros((NI_, 8, 8))
for s in range(0, len(Cp), 50000):
    c, u = Cp[s:s + 50000], U[Up[s:s + 50000]]
    z = th[0] * np.einsum('nd,nkd->nk', u, S1[c]); zz = np.c_[z, np.full(len(z), th[1])]; zz -= zz.max(1, keepdims=True)
    p = np.exp(zz); p /= p.sum(1, keepdims=True); w = (p[:, :10] * (1 - p[:, :10])).ravel()
    uu = np.repeat(np.einsum('nd,ne->nde', u, u), 10, 0); np.add.at(L1, c.ravel(), w[:, None, None] * uu)
clk_u, clk_i = _k // NI_, _k % NI_
sk = ~Yp; sk_k = np.unique(np.repeat(Up, 10)[sk.ravel()] * NI_ + Cp[sk]); sk_k = sk_k[~np.isin(sk_k, _k)]
for uu_, ii_, wt in ((clk_u, clk_i, 1.0), (sk_k // NI_, sk_k % NI_, 0.25)):
    for s in range(0, len(uu_), 500000):
        u = U[uu_[s:s + 500000]]; np.add.at(L2, ii_[s:s + 500000], wt * np.einsum('nd,ne->nde', u, u))
log(f'R35 Fishers: trace Lam1 median {np.median(np.trace(L1, axis1=1, axis2=2)):.2f}, Lam2 median {np.median(np.trace(L2, axis1=1, axis2=2)):.2f}')
V0 = g['V']; base.update(run('production sphfit at this cut', V0, V0))
run('R18g alone', S1, S1)
VR = unit(0.65 * S1 + 0.35 * S2); run('R25 scalar 0.65/0.35', VR, VR)
I8 = np.eye(8)[None]
for r in (0.03, 0.1, 0.3, 1.0, 3.0):
    for eps in (1.0,):
        A = L1 + r * L2 + eps * I8; b = np.einsum('nde,ne->nd', L1, S1) + r * np.einsum('nde,ne->nd', L2, S2) + eps * (0.65 * S1 + 0.35 * S2)
        Vf = unit(np.linalg.solve(A, b[:, :, None])[:, :, 0]); run(f'R35 fused r {r} (eps {eps}, prior = R25 scalar)', Vf, Vf)
log('done')
