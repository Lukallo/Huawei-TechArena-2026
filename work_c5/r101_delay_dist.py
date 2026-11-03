# delay (event time - user's last train event) distribution: val rows (pool, cut C4) vs eval events (cut C7)
import numpy as np
T = np.load('data/train.npz'); E = np.load('data/eval.npz'); Z = np.load('C:/Users/luka/magpie_pool/pool_r6_rg.npz')
C4, C7 = 1737331200 + 4 * 86400, 1737331200 + 7 * 86400
def last_before(cut):
    m = T['e_ts'] < cut; l = np.full(54456, -1, np.int64); np.maximum.at(l, T['e_user'][m].astype(np.int64), T['e_ts'][m]); return l
lv = last_before(C4); ev = T['r_ev'][Z['va_rowidx']][::10]; uv = T['e_user'][ev].astype(np.int64)
dv = (T['e_ts'][ev] - lv[uv]) / 3600.; dv = dv[lv[uv] >= 0]
le = last_before(C7); ue = E['e_user'].astype(np.int64); de = (E['e_ts'] - le[ue]) / 3600.; de = de[le[ue] >= 0]
q = [10, 25, 50, 75, 90]
print('val  delay h quantiles', np.round(np.percentile(dv, q), 1), f'share > 48h {np.mean(dv > 48):.3f}, temp(tau48) mean {np.exp(-dv / 48).mean():.3f}')
print('eval delay h quantiles', np.round(np.percentile(de, q), 1), f'share > 48h {np.mean(de > 48):.3f}, temp(tau48) mean {np.exp(-de / 48).mean():.3f}')
