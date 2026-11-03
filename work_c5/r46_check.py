import sys, numpy as np
sys.path.insert(0, 'tools/loop')
from mg_c4_twin3_common import C4, NI, NU, unit
TR = np.load('work_c4/twin3/truth.npz'); Vt, Ut = TR['V'].astype(float), TR['U'].astype(float)
z = np.load('work_c5/box4_r23_est.npz'); mV, mU = unit(z['mV'].astype(float)), unit(z['mU'].astype(float))
T = np.load('work_c4/twin3/train.npz'); ets = T['e_ts']; C = T['r_item'].reshape(-1, 10); Y = T['r_click'].reshape(-1, 10).astype(bool)
pre = ets < C4; ncl = np.bincount(C[pre][Y[pre]], minlength=NI)
g = ncl >= 31; A = np.linalg.lstsq(mV[g], Vt[g], rcond=None)[0]
c = (unit(mV @ A) * Vt).sum(1); cu = (unit(mU @ A) * Ut).sum(1)
print('box4 posterior mean vs MY truth: items 1-10 / 11-30 / 31+:', [round(float(c[(ncl >= a) & (ncl <= b)].mean()), 4) for a, b in ((1, 10), (11, 30), (31, 10**9))], 'users mean', round(float(cu.mean()), 4))
S = unit(np.load('work_c4/twin3/sphfit_c1737676800_k14_lw.npy').astype(float)); A2 = np.linalg.lstsq(S[g], Vt[g], rcond=None)[0]
c2 = (unit(S @ A2) * Vt).sum(1); print('my sphfit vs my truth items 1-10:', round(float(c2[(ncl >= 1) & (ncl <= 10)].mean()), 4))
print('samples', z['U'].shape, z['V'].shape)
