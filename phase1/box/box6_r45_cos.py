#!/usr/bin/env python3
"""box6 R136: is the R45 Langevin posterior a BETTER taste estimator than point Rocchio?
On the v6q twin (truth known): cos(mU, Ut) vs cos(U_rocchio, Ut); cos(mV, Vt) vs cos(Vhat, Vt).
Also per-sample cos (posterior spread) and the PP row-level taste correlation with truth."""
import os, sys, numpy as np
sys.path.insert(0, 'box')
from mg_c4_twin3_common import C4, NU, NI, unit, user_sum
D = os.environ.get('D', 'box/work/twin6q'); S = os.environ.get('SAMPLES', f'{D}/r45.npz')
T = np.load(f'{D}/train.npz'); tr = np.load(f'{D}/truth.npz', allow_pickle=True); z = np.load(S)
o = np.argsort(T['r_ev'], kind='stable'); C = T['r_item'][o].reshape(-1, 10).astype(np.int64); y = T['r_click'][o].reshape(-1, 10).astype(bool)
eu = T['e_user'].astype(np.int64); ets = T['e_ts'].astype(np.int64); hoff = T['h_off']; hitem = T['h_item'].astype(np.int64); hts = T['h_ts'].astype(np.int64)
Vt = unit(tr['V'].astype(np.float64)); Vh = unit(tr['Vhat'].astype(np.float64)); Ut = unit(tr['U'].astype(np.float64))
mU = unit(z['mU'].astype(np.float64)); mV = unit(z['mV'].astype(np.float64)); Us = z['U'].astype(np.float64); Vs = z['V'].astype(np.float64)
pre = ets < C4; pc = np.flatnonzero(y[pre].ravel()); pcu = np.repeat(eu[pre], 10)[pc]; pci = C[pre].ravel()[pc]
hu = np.repeat(eu, np.diff(hoff)); mk = hts < C4; cu = np.r_[pcu, hu[mk]]; ci = np.r_[pci, hitem[mk]]
key = np.unique(cu * NI + ci); Ue = unit(user_sum(key // NI, key % NI, Vh))
nclk = np.bincount(key // NI, minlength=NU); ok = nclk >= 3
cUe = (Ue * Ut).sum(1); cUm = (mU * Ut).sum(1)
cVh = (Vh * Vt).sum(1); cVm = (mV * Vt).sum(1)
print(f'users>=3 clicks {ok.sum():,}; samples {len(Us)}; beta {float(z["params"][0]):.3f}')
print(f'U: Rocchio cos {cUe[ok].mean():.4f} | PP mean cos {cUm[ok].mean():.4f}  (all users {cUm.mean():.4f})')
print(f'V: Vhat    cos {cVh.mean():.4f} | PP mean cos {cVm.mean():.4f}')
sc = np.array([((unit(Us[k]) * Ut).sum(1)[ok]).mean() for k in range(len(Us))])
sv = np.array([(unit(Vs[k]) * Vt).sum(1).mean() for k in range(len(Vs))])
print(f'per-sample U cos {sc.mean():.4f} +- {sc.std():.4f} (min {sc.min():.4f}); V cos {sv.mean():.4f} +- {sv.std():.4f}')
print(f'corr(cos U vs nclk) {np.corrcoef(cUm[ok], nclk[ok])[0,1]:.3f}')
print('R45_COS_DONE')
