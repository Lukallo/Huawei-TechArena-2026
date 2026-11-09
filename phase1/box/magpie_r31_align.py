# R31 (b) helper: align a K-dim view (sALS16 / l1PQ) into R18g's 8-D frame exactly as box/r25_build.py does
# (lstsq on items with >= 10 distinct click cells < CUT), unit rows, so osprey's R18 mixer can take it as VHAT.
#   python box/magpie_r31_align.py <DATA_DIR> <CUT> <R18g.npy> <view.npy|npz> <out.npy>
import sys, numpy as np
D, CUT, P18, PV, OUT = sys.argv[1], int(sys.argv[2]), *sys.argv[3:6]
NI = 50000; unit = lambda X: X / (np.linalg.norm(X, axis=-1, keepdims=True) + 1e-9)
T = np.load(f'{D}/train.npz'); eu = T['e_user'].astype(np.int64); ets = T['e_ts']
o = np.argsort(T['r_ev'], kind='stable'); C = T['r_item'][o].reshape(-1, 10).astype(np.int64); Y = T['r_click'][o].reshape(-1, 10).astype(bool)
hu = np.repeat(eu, np.diff(T['h_off'])); ok = T['h_ts'] < CUT; pre = ets < CUT
k = np.union1d(np.unique(hu[ok] * NI + T['h_item'][ok]), np.unique(np.repeat(eu[pre], 10)[Y[pre].ravel()] * NI + C[pre][Y[pre]]))
g = np.bincount(k % NI, minlength=NI) >= 10
S = unit(np.load(P18).astype(np.float64))
z = np.load(PV); Q = (z[z.files[0]] if PV.endswith('.npz') and 'V' not in z.files else z['V'] if PV.endswith('.npz') else z).astype(np.float64)
if PV.endswith('.npz') and 'Q' in z.files: Q = z['Q'].astype(np.float64)
A = unit(unit(Q) @ np.linalg.lstsq(unit(Q)[g], S[g], rcond=None)[0])
np.save(OUT, A.astype(np.float32)); print('saved', OUT, A.shape, 'mean cos to R18g', float((A * S).sum(1).mean()))
