# day-6 first-event rows (each user's first event in [C6, C6 + DAY)), slate-contiguous, for testing CUTDAY=6 ROWS=...
import numpy as np
T = np.load('data/train.npz'); T0, DAY = 1737331200, 86400; C6 = T0 + 6 * DAY
e = np.flatnonzero((T['e_ts'] >= C6) & (T['e_ts'] < C6 + DAY)); e = e[np.lexsort((T['e_ts'][e], T['e_user'][e]))]
_, f = np.unique(T['e_user'][e], return_index=True); ev = np.sort(e[f])
o = np.argsort(T['r_ev'], kind='stable'); st = np.searchsorted(T['r_ev'][o], ev); rows = o[(st[:, None] + np.arange(10)).ravel()]
assert (T['r_ev'][rows].reshape(-1, 10) == ev[:, None]).all(); np.save('work_c5/r152_rows_day6.npy', rows); print(len(ev), 'events', len(rows), 'rows')
