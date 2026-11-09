# R25 per-cutoff recipe (post-hoc J46-style averaging on top of R18g). No labels beyond < CUT, no twin needed.
#   python sals_any.py <DATA_DIR> <CUT> 0.25 rand  sals16_c<CUT>.npy    # = r19 fit_sals.py recipe (K16 A0.3 LAM3 SW20 seed0)
#   python sals_any.py <DATA_DIR> <CUT> 0.1  svd   l1pq_c<CUT>.npy      # = magpie mg_l1_sals K16_A0.3_L3.0_W0.1_B0_svd (bit-identical at C4)
#   python build_r25.py <DATA_DIR> <CUT> <R18g.npy> sals16_c<CUT>.npy l1pq_c<CUT>.npy <OUT.npy>
# V = unit(0.65*R18g + 0.0875*align(sals16) + 0.2625*align(l1pq)); align(Q) = unit(Q @ lstsq(Q[g], R18g[g])),
# g = items with >= 10 distinct (user,item) click cells before CUT (train.npz history h_ts<CUT  U  slate clicks e_ts<CUT).
import sys, numpy as np
D, CUT, P18, PS, PL, OUT = sys.argv[1], int(sys.argv[2]), *sys.argv[3:7]
NI = 50000; unit = lambda X: X / (np.linalg.norm(X, axis=-1, keepdims=True) + 1e-9)
T = np.load(f'{D}/train.npz'); eu = T['e_user'].astype(np.int64); ets = T['e_ts']
o = np.argsort(T['r_ev'], kind='stable'); C = T['r_item'][o].reshape(-1, 10).astype(np.int64); Y = T['r_click'][o].reshape(-1, 10).astype(bool)
hu = np.repeat(eu, np.diff(T['h_off'])); ok = T['h_ts'] < CUT; pre = ets < CUT
k = np.union1d(np.unique(hu[ok] * NI + T['h_item'][ok]), np.unique(np.repeat(eu[pre], 10)[Y[pre].ravel()] * NI + C[pre][Y[pre]]))
g = np.bincount(k % NI, minlength=NI) >= 10
S = unit(np.load(P18).astype(np.float64))
al = lambda Q: unit(Q @ np.linalg.lstsq(Q[g], S[g], rcond=None)[0])
V = unit(0.65 * S + 0.35 * (0.25 * al(np.load(PS).astype(np.float64)) + 0.75 * al(np.load(PL).astype(np.float64))))
np.save(OUT, V.astype(np.float32)); print('saved', OUT, V.shape, 'cos to R18g', (V * S).sum(1).mean(), 'align items', g.sum())
