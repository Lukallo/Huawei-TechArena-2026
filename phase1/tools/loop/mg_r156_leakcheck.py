# Leak check (magpie, after mia's audit): f24's warm-up key set uses histories of ALL train events. Does any warm-up click (h_ts < T0)
# appear ONLY in histories of events later than the user's val event (pool order) / later than C4 for users with no val event?
import numpy as np
T0, DAY, NI = 1737331200, 86400, 50000; C4 = T0 + 4 * DAY
T = np.load('data/train.npz'); Z = np.load('C:/Users/luka/magpie_pool/pool_r6_rg.npz'); ri = Z['va_rowidx']
vev = T['r_ev'][ri][::10]; vu = T['e_user'][vev].astype(np.int64)
vts = np.full(54456, np.iinfo(np.int64).max); vts[vu] = T['e_ts'][vev]               # val event time per val user
eu = T['e_user'].astype(np.int64); ets = T['e_ts']
hu = np.repeat(eu, np.diff(T['h_off'])); hev_ts = np.repeat(ets, np.diff(T['h_off'])); m = T['h_ts'] < T0
key = (hu[m] * NI + T['h_item'][m]) * (1 << 22) + (T['h_ts'][m] - T0 + 30 * DAY) // 60
allk = np.unique(key)
lim = np.where(vts[hu[m]] < np.iinfo(np.int64).max, vts[hu[m]], C4)                  # allowed: histories of events at or before the val event (or < C4)
okk = np.unique(key[hev_ts[m] <= lim])
extra = np.setdiff1d(allk, okk); xu = extra // (NI * (1 << 22))
print(f'warm-up keys all {len(allk):,}; visible by the val event {len(okk):,}; ONLY in later histories {len(extra):,} ({len(extra) / len(allk):.5%}), users {len(np.unique(xu)):,}, of which val users {np.isin(np.unique(xu), vu).sum():,}')
