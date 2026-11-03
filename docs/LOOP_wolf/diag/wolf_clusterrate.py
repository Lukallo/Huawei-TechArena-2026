#!/usr/bin/env python3
"""W4 user x item-cluster click rate (Wolf): discrete, non-geometric taste trait. Items clustered by k-means on the joint-MAP
V (b14). Per user u and cluster c over events < C4: r_uc = (clk_uc + A * q_u * L_c) / (imp_uc + A), q_u = user click-per-
impression rate (beta-shrunk), L_c = cluster lift (cluster CTR / global). Warm-up history clicks (h_ts < T0) added as clicks
with WARMIMP pseudo-impressions each. Columns (val rows, pool order): full = log r_uc(i); lift = log r_uc(i) - log q_u.
Leak-free: labels/impressions < C4 and warm-up < T0 only.
"""
import os, numpy as np
from sklearn.cluster import MiniBatchKMeans
T0, DAY, NU, NI = 1737331200, 86400, 54456, 50000; CUT = T0 + 4 * DAY
OUTD = os.environ.get('OUTD', '/home/user/work/w4'); os.makedirs(OUTD, exist_ok=True); WI = float(os.environ.get('WARMIMP', 3))
T = np.load('/home/user/cdev/data/train.npz'); o = np.argsort(T['r_ev'], kind='stable')
cand = T['r_item'][o].reshape(-1, 10).astype(np.int64); yev = T['r_click'][o].reshape(-1, 10)
pre = np.flatnonzero(T['e_ts'] < CUT); eu = np.repeat(T['e_user'][pre].astype(np.int64), 10); ci = cand[pre].ravel(); cy = yev[pre].ravel().astype(float)
hu = np.repeat(T['e_user'].astype(np.int64), np.diff(T['h_off'])); m = T['h_ts'] < T0
k = np.unique((hu[m] * NI + T['h_item'][m]) * (1 << 22) + (T['h_ts'][m] - T0 + 30 * DAY) // 60); wu = k // (NI * (1 << 22)); wi = (k // (1 << 22)) % NI
V = np.load('/home/user/work/r10/joint_b14.npz')['V']; V = V / np.maximum(np.linalg.norm(V, axis=1, keepdims=True), 1e-9)
ri = np.load('/home/user/cdev/adx/pool_rg/pool_r6_rg.npz')['va_rowidx']; vu = T['r_user'][ri].astype(np.int64); vi = T['r_item'][ri].astype(np.int64)
std = lambda v: ((v - v.mean()) / v.std()).astype(np.float32)
nu = np.bincount(eu, minlength=NU) + WI * np.bincount(wu, minlength=NU); ku = np.bincount(eu, weights=cy, minlength=NU) + np.bincount(wu, minlength=NU)
g0 = ku.sum() / nu.sum(); q = (ku + 20 * g0) / (nu + 20)
NS = int(os.environ.get('SEEDS', 1))
for KC in [int(x) for x in os.environ.get('KC', '32,128,512').split(',')]:
    for A in [float(a) for a in os.environ.get('AS', '5,20').split(',')]:
        lf, ll = 0.0, 0.0
        for sd in range(NS):
            lab = MiniBatchKMeans(KC, random_state=sd + int(os.environ.get('SOFF', 0)), n_init=3, batch_size=8192).fit(V).labels_
            cc = lab[ci]; cw = lab[wi]
            L = (np.bincount(cc, weights=cy, minlength=KC) + np.bincount(cw, minlength=KC)) / (np.bincount(cc, minlength=KC) + WI * np.bincount(cw, minlength=KC)) / g0
            key = eu * KC + cc; kw = wu * KC + cw
            imp = np.bincount(key, minlength=NU * KC) + WI * np.bincount(kw, minlength=NU * KC); clk = np.bincount(key, weights=cy, minlength=NU * KC) + np.bincount(kw, minlength=NU * KC)
            vk = vu * KC + lab[vi]; prior = q[vu] * L[lab[vi]]; r = (clk[vk] + A * prior) / (imp[vk] + A)
            lf = lf + np.log(r) / NS; ll = ll + (np.log(r) - np.log(q[vu])) / NS
        tag = f'k{KC}_a{A:g}' + (f'_o{os.environ["SOFF"]}' if os.environ.get('SOFF') else '') + (f'_s{NS}' if NS > 1 else '')
        np.save(f'{OUTD}/w4_full_{tag}_va.npy', std(lf)); np.save(f'{OUTD}/w4_lift_{tag}_va.npy', std(ll)); print('written', tag, flush=True)
