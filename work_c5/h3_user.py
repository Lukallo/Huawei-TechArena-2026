# C6 H3: user-side averaging. Rocchio user from avg vectors vs + sALS fitted user factor P (mapped by the item alignment M)
import numpy as np, scipy.sparse as sp
src = open('work_c5/stage_real.py').read().split("F = np.load(")[0]
g = {}; exec(compile(src, 's', 'exec'), g)
unit, n_item, Lu, Li, Su, Si, NU, NI, eu, C, Y, VE = (g[k] for k in 'unit n_item Lu Li Su Si NU NI eu C Y VE'.split())
user_sum = g['user_sum']; _solve = g['_solve']
gg = n_item >= 10
R = unit(np.load('data/sphfit_c1737676800_k24_lw.npy').astype(float))
Q = np.load('work_c5/real_sals16.npy').astype(float)
# refit sALS user factors against the saved Q (one half-sweep), same weights as the item fit
A, WS, LAM = 0.3, 0.25, 3.0
U_ = np.r_[Lu, Su]; I_ = np.r_[Li, Si]; t = np.r_[np.ones(len(Lu)), -A * np.ones(len(Su))]; w = np.r_[np.ones(len(Lu)), WS * np.ones(len(Su))]
Wu = sp.csr_matrix((w, (U_, I_)), shape=(NU, NI)); WTu = sp.csr_matrix((w * t, (U_, I_)), shape=(NU, NI))
P = _solve(Wu, WTu, Q, LAM)
M = np.linalg.lstsq(unit(Q)[gg], R[gg], rcond=None)[0]
Va = unit(0.65 * R + 0.35 * unit(unit(Q) @ M))
# user map: the sALS score is p.q; in R space use P @ pinv-like map: fit L so that unit(Q) @ M ~ R; p.q = p.(Q) -> map p by solving
L = np.linalg.lstsq(Va[gg], Q[gg], rcond=None)[0]          # Q ~ Va L  =>  p.q ~ (L p).va
Pu = P @ L.T
def stage(Uu, V):
    S = np.einsum('nd,nkd->nk', Uu[eu[VE]], V[C[VE]]); yv = Y[VE]; s1 = S[yv][:, None]
    return (((S < s1) & ~yv).sum(1) + 0.5 * ((S == s1) & ~yv).sum(1)) / 9
Ur = unit(user_sum(Lu, Li, Va)); base = stage(Ur, Va)
print(f'2-way Rocchio user: {base.mean():.5f}')
for lam in (0.1, 0.25, 0.5, 1.0):
    d = stage(unit(Ur + lam * unit(Pu)), Va) - base
    print(f'user + {lam} * sALS P: {d.mean():+.5f} (SE {d.std() / np.sqrt(len(d)):.5f})', flush=True)
d = stage(unit(Pu), Va) - base; print(f'sALS P alone: {d.mean():+.5f}')
