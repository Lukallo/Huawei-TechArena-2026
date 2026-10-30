# Discoverer round 9 (audit): which K_SVD built data/final_* ? run_mnl_tsf.sh rebuilds the shared final cache per K
# (last: K28, 29 Oct 14:12), but r5b_q11_family.py / r5b_slatenet_expo.py final mode read it as "the tsn24 final
# cache". Recompute sph_full (8-sphere, K-specific sphfit file) for eval rows with the K24 and K28 sphere fits and
# compare with the cached column.
import numpy as np
DAY, T0 = 86400, 1737331200; CUT = T0 + 7 * DAY
T = dict(np.load('data/train.npz')); E = dict(np.load('data/eval.npz')); meta = np.load('data/meta.npz')
NU, NI = int(meta['n_users']), int(meta['n_items'])
for D in (T, E):
    D['r_ts'] = D['e_ts'][D['r_ev']]; D['h_ev'] = np.repeat(np.arange(len(D['e_ts'])), np.diff(D['h_off']))
us, its, tss = [], [], []
for D in (T, E):
    us.append(D['e_user'][D['h_ev']]); its.append(D['h_item']); tss.append(D['h_ts'])
m = T['r_click'] == 1; us.append(T['r_user'][m]); its.append(T['r_item'][m]); tss.append(T['r_ts'][m])
u = np.concatenate(us).astype(np.int64); i = np.concatenate(its).astype(np.int64); ts = np.concatenate(tss)
m0 = ts.min() // 60; key = np.unique(((u * NI + i) << 17) | (ts // 60 - m0))
ts = ((key & ((1 << 17) - 1)) + m0) * 60; ui = key >> 17; pre = ts < CUT
lu, li = (ui[pre] // NI), (ui[pre] % NI)
cols = open('data/final_cols.txt').read().split(); j = cols.index('sph_full')
R = np.load('data/final_Rev.npy')[:20000]; X = np.load('data/final_Xev.npy', mmap_mode='r')[:20000, j]
ru, ri = E['r_user'][R], E['r_item'][R]
ucnt = np.bincount(lu, minlength=NU).astype(np.float32)[:, None]
for k in (14, 16, 20, 24, 28):
    try:
        Vs = (np.load(f'data/sphfit_c{CUT}_k{k}_prod.npy') * 3.0).astype(np.float32)
    except FileNotFoundError:
        print(f'k{k}: no sphfit file'); continue
    Qa = np.zeros((NU, 8), np.float32); np.add.at(Qa, lu, Vs[li]); Qa /= np.maximum(ucnt, 1)
    s = np.einsum('ij,ij->i', Qa[ru], Vs[ri])
    print(f'K{k}: max |recomputed - cached sph_full| {np.abs(s - X).max():.2e}, corr {np.corrcoef(s, X)[0, 1]:.5f}')
