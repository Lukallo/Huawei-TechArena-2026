# Frame rows for box3's R166 posterior-feature member: for k = 1..6, ALL train events in [T0 + k d, T0 + (k+1) d), slate-contiguous
# in r_ev order (10 rows per event). Writes work_c5/frames/c{k}_rows.npy.
import numpy as np
T = np.load('data/train.npz'); T0, DAY = 1737331200, 86400
o = np.argsort(T['r_ev'], kind='stable'); rev = T['r_ev'][o]
for k in range(1, 7):
    ev = np.flatnonzero((T['e_ts'] >= T0 + k * DAY) & (T['e_ts'] < T0 + (k + 1) * DAY))
    st = np.searchsorted(rev, ev); rows = o[(st[:, None] + np.arange(10)).ravel()]
    assert (T['r_ev'][rows].reshape(-1, 10) == ev[:, None]).all()
    np.save(f'work_c5/frames/c{k}_rows.npy', rows); print(k, len(ev), 'events', len(rows), 'rows')
