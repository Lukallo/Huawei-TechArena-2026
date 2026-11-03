# R39 scalar attenuation on twin v3: ML fit of beta, gamma, outside c0 + c1 logit(no-click rate) on events < C4 with Rocchio
# users of a given item-vector set (true V, sphfit, avg(sphfit, sALS) ~ R25 quality, FT), vs the TRUE beta / gamma.
import sys, json, numpy as np
from scipy.optimize import minimize
sys.path.insert(0, 'tools/loop')
from mg_c4_twin3_common import C4, NU, NI, unit, user_sum
D_ = 'work_c4/twin3'; T = np.load(f'{D_}/train.npz'); Z = np.load(f'{D_}/twin.npz'); TR = np.load(f'{D_}/truth.npz'); P = json.loads(str(TR['params']))
eu = T['e_user'].astype(np.int64); ets = T['e_ts']; C = T['r_item'].reshape(-1, 10).astype(np.int64); Y = T['r_click'].reshape(-1, 10).astype(bool)
pre = np.flatnonzero(ets < C4)
from mg_c4_twin3_common import first_events, DAY
HO = first_events(eu, ets, C4, C4 + 3 * DAY); Cp, Yp, Up = C[HO], Y[HO], eu[HO]; Rp = Z['rep'][HO].astype(float)   # HELD-OUT events; users/rates from < C4
hoff = T['h_off']; hu = np.repeat(eu, np.diff(hoff)); ok = T['h_ts'] < C4
key = np.unique(np.r_[hu[ok] * NI + T['h_item'][ok], np.repeat(eu[pre], 10)[Y[pre].ravel()] * NI + C[pre][Y[pre]]])
_n = np.bincount(eu[pre], minlength=NU).astype(float); _k = np.bincount(eu[pre], weights=~Y[pre].any(1), minlength=NU)
r0 = _k.sum() / _n.sum(); rt = (_k + 5 * r0) / (_n + 5); chat = np.log(rt / (1 - rt)); yo = (~Yp.any(1)).astype(float)
def fit(U, V, tag):
    F = np.einsum('nd,nkd->nk', U[Up], V[Cp])
    def nll(th):
        z = th[0] * F + th[1] * Rp; z0 = th[2] + th[3] * chat[Up]; m = np.maximum(z.max(1), z0)
        return -((z * Yp).sum(1) + z0 * yo - (m + np.log(np.exp(z - m[:, None]).sum(1) + np.exp(z0 - m)))).mean()
    th = minimize(nll, np.array([5.0, 0.3, 1.0, 1.0]), method='L-BFGS-B').x
    print(f'{tag:34s} beta {th[0]:.3f} gamma {th[1]:+.3f} c0 {th[2]:.3f} c1 {th[3]:.3f} | NLL {nll(th):.5f}', flush=True)
print(f"TRUE: beta {P['beta']:.3f} gamma {P['gamma']:+.3f} c0 {P['c0']:.3f} sigma {P['sigma']:.3f} (no-click utility; exposure terms not in this fit)")
Vt, Ut = TR['V'].astype(float), TR['U'].astype(float)
fit(Ut, Vt, 'true U, true V')
fit(unit(user_sum(key // NI, key % NI, Vt)), Vt, 'Rocchio U, true V')
for nm in ('sphfit', 'avg_sph_sals', 'avg_sph_ft_sals', 'ftprod'):
    V = unit(np.load(f'work_c5/V_{nm}.npy').astype(float)); fit(unit(user_sum(key // NI, key % NI, V)), V, f'Rocchio U, {nm}')
