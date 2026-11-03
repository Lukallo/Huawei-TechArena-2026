import sys, numpy as np
sys.path.insert(0, 'tools/loop')
from mg_c4_twin3_common import C4, DAY, NU, NI, unit, user_sum, first_events
T = np.load('work_c4/twin3/train.npz'); eu = T['e_user'].astype(np.int64); ets = T['e_ts']
C = T['r_item'].reshape(-1, 10).astype(np.int64); Y = T['r_click'].reshape(-1, 10).astype(bool)
hoff = T['h_off']; hu = np.repeat(eu, np.diff(hoff)); ok = T['h_ts'] < C4; pre = ets < C4
k = np.unique(np.r_[hu[ok] * NI + T['h_item'][ok], np.repeat(eu[pre], 10)[Y[pre].ravel()] * NI + C[pre][Y[pre]]]); Lu, Li = k // NI, k % NI
VE = first_events(eu, ets, C4, C4 + DAY); VE = VE[Y[VE].sum(1) == 1]
for n in sys.argv[1:]:
    V = unit(np.load(f'work_c5/V_{n}.npy').astype(float)); U = unit(user_sum(Lu, Li, V))
    S = np.einsum('nd,nkd->nk', U[eu[VE]], V[C[VE]]); yv = Y[VE]; sp_ = S[yv][:, None]
    w = (((S < sp_) & ~yv).sum(1) + 0.5 * ((S == sp_) & ~yv).sum(1)) / 9
    print(f'{n:16s} stage within {w.mean():.5f}')
