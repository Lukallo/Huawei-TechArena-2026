import sys, numpy as np
sys.path.insert(0, 'tools/loop')
from mg_c4_twin3_common import C4, NI, unit
D = 'work_c4/twin3'; T = np.load(f'{D}/train.npz'); eu = T['e_user'].astype(np.int64); ets = T['e_ts']
C = T['r_item'].reshape(-1, 10).astype(np.int64); Y = T['r_click'].reshape(-1, 10).astype(bool)
hu = np.repeat(eu, np.diff(T['h_off'])); ok = T['h_ts'] < C4; pre = ets < C4
k = np.union1d(np.unique(hu[ok] * NI + T['h_item'][ok]), np.unique(np.repeat(eu[pre], 10)[Y[pre].ravel()] * NI + C[pre][Y[pre]]))
g = np.bincount(k % NI, minlength=NI) >= 10
S = unit(np.load(f'{D}/sphfit_c{C4}_k14_lw.npy').astype(np.float64))
al = lambda Q: unit(unit(Q) @ np.linalg.lstsq(unit(Q)[g], S[g], rcond=None)[0])
V = unit(0.65 * S + 0.35 * (0.25 * al(np.load('work_c5/V_sals16.npy').astype(np.float64)) + 0.75 * al(np.load('work_c5/tw_l1pq.npy').astype(np.float64))))
np.save('work_c5/V_tw_r25.npy', V.astype(np.float32)); print('saved twin R25 analogue; cos to sphfit', (V * S).sum(1).mean(), 'align items', g.sum())
