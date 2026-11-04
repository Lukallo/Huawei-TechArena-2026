import numpy as np, lightgbm as lgb
from sklearn.metrics import roc_auc_score as A
T0, DAY = 1737331200, 86400; C2, C3, C7 = T0 + 2 * DAY, T0 + 3 * DAY, T0 + 7 * DAY; NU, NI = 54456, 50000
Tz = np.load('/home/user/cdev/data/train.npz'); T = {k: Tz[k] for k in Tz.files}
r_ev = T['r_ev']; ets = T['e_ts']; eus = T['e_user'].astype(np.int64); ho = T['h_off']
def first_events(c, end):
    m = (ets > c) & (ets <= end); idx = np.flatnonzero(m); o = np.lexsort((ets[idx], eus[idx])); idx = idx[o]
    _, f = np.unique(eus[idx], return_index=True); return np.sort(idx[f])
rows_of = np.argsort(r_ev, kind='stable')   # row positions grouped by event (10 per event)
def frame(c, end, vec):
    ev = first_events(c, end); R = rows_of.reshape(-1, 10)[ev].ravel(); it = T['r_item'][R].astype(np.int64); y = T['r_click'][R]
    pre = ets[r_ev] < c; imp = np.bincount(T['r_item'][pre], minlength=NI).astype(float); clk = np.bincount(T['r_item'][pre & (T['r_click'] == 1)], minlength=NI).astype(float)
    pe = ets < c; nev = np.bincount(eus[pe], minlength=NU).astype(float); hc = np.zeros(NU); np.add.at(hc, eus[pe], (T['r_click'][rows_of.reshape(-1, 10)[np.flatnonzero(pe)]].sum(1) > 0).astype(float))
    g = hc.sum() / max(nev.sum(), 1); hcr = (hc + 5 * g) / (nev + 5)
    V = np.load(vec).astype(np.float64); V /= np.linalg.norm(V, axis=1, keepdims=True).clip(1e-12)
    u = eus[ev]; F = np.zeros((len(ev), 10, 10))
    for k, e in enumerate(ev):
        hi = T['h_item'][ho[e]:ho[e + 1]]; ht = T['h_ts'][ho[e]:ho[e + 1]]; hi = hi[ht < c]
        uv = V[hi].sum(0) if len(hi) else np.zeros(8); nn = np.linalg.norm(uv); uv = uv / nn if nn > 0 else uv
        ii = it[k * 10:(k + 1) * 10]
        F[k, :, 0] = np.log1p(clk[ii]); F[k, :, 1] = np.log1p(imp[ii]); F[k, :, 2] = (clk[ii] + 1) / (imp[ii] + 8)
        F[k, :, 3] = np.log1p(nev[u[k]]); F[k, :, 4] = hcr[u[k]]; F[k, :, 5] = np.isin(ii, hi); F[k, :, 6] = len(hi); F[k, :, 7] = V[ii] @ uv
        F[k, :, 8] = (ets[e] - c) / 3600.0; F[k, :, 9] = F[k, :, 7] - F[k, :, 7].mean()
    return ev, R, F.reshape(-1, 10), y
ev2, R2, F2, y2 = frame(C2, C3, '/home/user/work/in/sphfit_c1737504000_k24_r25gb1.npy')
ev3, R3, F3, y3 = frame(C3, C7, '/home/user/work/in/sphfit_c1737590400_k24_r25gb1.npy')
print('C2 frame events', len(ev2), 'C3 scored events', len(ev3), 'C3 delay>=72h share', np.mean(F3[::10, 8] >= 72).round(4))
m = lgb.train(dict(objective='binary', learning_rate=0.05, num_leaves=31, min_data_in_leaf=200, verbose=-1, seed=0), lgb.Dataset(F2, y2), 400)
p = m.predict(F3); print('base AUC on C3 scored', round(A(y3, p), 5), '| w/o delay feature?')
np.save('c3_rows.npy', R3); np.save('c3_ev.npy', ev3); np.save('c3_y.npy', y3); np.save('c3_base.npy', p); np.save('c3_delay_h.npy', np.repeat(F3[::10, 8], 10))
