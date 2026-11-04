import sys, numpy as np
T0, DAY = 1737331200, 86400; C4 = T0 + 4 * DAY
Tz = np.load('/home/user/cdev/data/train.npz'); T = {k: Tz[k] for k in ('r_ev', 'r_item', 'r_click', 'e_ts')}
ri = np.load('/home/user/cdev/adx/pool_rg/pool_r6_rg.npz')['va_rowidx']
items = T['r_item'][ri].astype(np.int64); NI = 50000
pre = T['e_ts'][T['r_ev']] < C4; ipre = np.bincount(T['r_item'][pre], minlength=NI).astype(float); cpre = np.bincount(T['r_item'][pre & (T['r_click'] == 1)], minlength=NI).astype(float)
ival = np.bincount(items, minlength=NI).astype(float)   # label-free: impressions in the scored val slates
r_pre = ipre / ipre.sum(); r_val = ival / ival.sum()
z = lambda v: ((v - v.mean()) / v.std()).astype(np.float32); dm = lambda v: (v.reshape(-1, 10) - v.reshape(-1, 10).mean(1, keepdims=True)).ravel()
cols = {'lival': np.log1p(ival)[items], 'trend': (np.log((ival + 1) / ival.sum()) - np.log((ipre + 1) / ipre.sum()))[items],
        'trend_dm': None}
cols['trend_dm'] = dm(cols['trend']); cols['lival_dm'] = dm(cols['lival'])
print('corr(trend, log pre CTR)', np.corrcoef(cols['trend'], np.log((cpre + 1) / (ipre + 8))[items])[0, 1].round(3))
from sklearn.metrics import roc_auc_score as A
y = np.load('/home/user/cdev/adx/pool_rg/pool_r6_rg.npz')['y_va']
for k, v in cols.items(): np.save(f'/home/user/work/jout/rt_{k}_va.npy', z(v)); print(k, 'raw AUC', round(A(y, v), 4))
