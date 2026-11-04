import sys, numpy as np
T0, DAY, NU, NI = 1737331200, 86400, 54456, 50000
Tz = np.load('/home/user/cdev/data/train.npz'); T = {k: Tz[k] for k in ('r_ev', 'r_user', 'r_item', 'r_click', 'e_ts', 'e_user', 'h_off', 'h_item', 'h_ts')}
key = lambda u, i, ts: (u.astype(np.int64) * NI + i) * (1 << 22) + (ts - T0 + 30 * DAY) // 60
for side in sys.argv[1:]:
    cut = T0 + {'va': 4, 'd6': 6, 'ev': 7}[side] * DAY
    V = np.load('/home/user/work/in/wolfin_joint_b14_c4.npz' if side != 'ev' else '/home/user/work/in/wolfin_joint_ev_b14_c7.npz')['V'].astype(np.float64); V /= np.linalg.norm(V, axis=1, keepdims=True).clip(1e-12)
    c1 = (T['r_click'] == 1) & (T['e_ts'][T['r_ev']] < cut)
    ks = [key(T['r_user'][c1], T['r_item'][c1].astype(np.int64), T['e_ts'][T['r_ev'][c1]])]
    hu = np.repeat(T['e_user'], np.diff(T['h_off'])); hm = T['h_ts'] < cut; ks.append(key(hu[hm], T['h_item'][hm].astype(np.int64), T['h_ts'][hm]))
    if side == 'ev':
        Ez = np.load('/home/user/cdev/data/eval.npz'); E = {k: Ez[k] for k in Ez.files}; xu = np.repeat(E['e_user'], np.diff(E['h_off'])); xm = E['h_ts'] < cut
        ks.append(key(xu[xm], E['h_item'][xm].astype(np.int64), E['h_ts'][xm]))
    k = np.unique(np.concatenate(ks)); cu = k // (NI * (1 << 22)); ci = (k // (1 << 22)) % NI
    n = np.bincount(cu, minlength=NU).astype(float); S = np.zeros((NU, 8)); np.add.at(S, cu, V[ci])
    mean = S / np.maximum(n, 1)[:, None]; x = np.where(n > 0, (1 - (mean ** 2).sum(1)) * n, 0.0); x = np.log1p(np.maximum(x, 0))
    if side == 'va': R = np.load('/home/user/cdev/adx/pool_rg/pool_r6_rg.npz')['va_rowidx']; su = T['r_user'][R].astype(np.int64)
    elif side == 'd6': su = T['r_user'][np.load('/home/user/work/d6/magpie_d6_rows.npy')].astype(np.int64)
    else: su = E['r_user'].astype(np.int64)
    col = x[su]; np.save(f'/home/user/work/spread/spread_{side}.npy', ((col - col.mean()) / col.std()).astype(np.float32))
    nn = n[su[::10]]; print(side, 'users', len(nn), '| clicks per scored user median', np.median(nn), '| 2-4 click share', round(float(((nn >= 2) & (nn <= 4)).mean()), 3), '| corr(x, log1p n)', np.corrcoef(col, np.log1p(n[su]))[0, 1].round(3))
