# FABLE6: is there a within-slate position effect the set-MNL ignores? CTR by within-slate position (pre-cut events,
# r_ev-stable order = row order inside the slate) + CTR of val rows by position; shapes of the V fits in data/.
import numpy as np, glob
T0, DAY = 1737331200, 86400; C4 = T0 + 4 * DAY
T = np.load('data/train.npz'); T = {k: T[k] for k in T.files}
o = np.argsort(T['r_ev'], kind='stable'); ev = T['r_ev'][o].reshape(-1, 10); yev = T['r_click'][o].reshape(-1, 10); ri_s = o.reshape(-1, 10)
assert (ev == ev[:, :1]).all()
pre = T['e_ts'][ev[:, 0]] < C4
print('pre-cut events', pre.sum(), 'CTR by within-slate position (row order):', np.round(yev[pre].mean(0), 4))
print('is the within-slate row order the raw row order?  monotone share:', np.mean(np.all(np.diff(ri_s, axis=1) > 0, axis=1)).round(3))
# same for post-cut events (val-ish)
print('post-cut CTR by position:', np.round(yev[~pre].mean(0), 4))
# item id order inside the slate?
it = T['r_item'][o].reshape(-1, 10); print('share of slates with items sorted ascending:', np.mean(np.all(np.diff(it, axis=1) > 0, axis=1)).round(3))
# val rows: pool order position
Z = np.load('C:/Users/luka/magpie_pool/pool_r6_rg.npz'); ri = Z['va_rowidx']; y = Z['y_va'].astype(int)
print('val CTR by pool position:', np.round(y.reshape(-1, 10).mean(0), 4))
for f in sorted(glob.glob('data/sphfit_c1737676800_k*_lw.npy'))[:2] + sorted(glob.glob('data/ft_c1737676800_k*_e8.npz'))[:1]:
    z = np.load(f); print(f, z.shape if hasattr(z, 'shape') else {k: z[k].shape for k in z.files})
