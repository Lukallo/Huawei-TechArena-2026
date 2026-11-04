# R170 C3 rows rebuilt from box3's definition: each user's FIRST event with e_ts in [C3, C4) (ties: lowest event id), 10-row slate
# blocks in r_ev order, events in increasing event index. Target md5 a75a00e6 (box3_c3_rows.npy), 34,912 events.
import numpy as np, hashlib
T = np.load('data/train.npz'); T0, DAY = 1737331200, 86400; C3 = T0 + 3 * DAY
e = np.flatnonzero((T['e_ts'] >= C3) & (T['e_ts'] < C3 + DAY)); e = e[np.lexsort((e, T['e_ts'][e], T['e_user'][e]))]
_, f = np.unique(T['e_user'][e], return_index=True); ev = np.sort(e[f])
o = np.argsort(T['r_ev'], kind='stable'); st = np.searchsorted(T['r_ev'][o], ev)
for dt in (np.int64, np.int32):
    rows = o[(st[:, None] + np.arange(10)).ravel()].astype(dt); np.save(f'work_c5/r170_c3_rows_{np.dtype(dt).name}.npy', rows)
    print(dt.__name__, len(ev), 'events', hashlib.md5(open(f'work_c5/r170_c3_rows_{np.dtype(dt).name}.npy', 'rb').read()).hexdigest()[:8])
