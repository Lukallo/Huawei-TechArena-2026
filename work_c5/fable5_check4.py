# CYCLE_FABLE5 pre-check 4: characterise the within-spread temperature gain (stand-in). Arms: g on combo9 alone, on combo9 + f24, on the
# full stand-in; 2-parameter (within g, between h); 2-bucket by slate-has-repeat; and the gain's dependence on the offsets' size.
import numpy as np, time
from sklearn.metrics import roc_auc_score as AUC
from scipy.stats import norm, rankdata
t0 = time.time()
T0, DAY = 1737331200, 86400; C4 = T0 + 4 * DAY; NU, NI = 54456, 50000
Z = np.load('C:/Users/luka/magpie_pool/pool_r6_rg.npz'); ri = Z['va_rowidx']; y = Z['y_va'].astype(int); N = len(y)
T = np.load('data/train.npz'); T = {k: T[k] for k in T.files}
fold = (T['r_ev'][ri].astype(np.int64) * 2654435761 % 2**32) % 4
vev = T['r_ev'][ri][::10]; hoff, hitem = T['h_off'], T['h_item'].astype(np.int64); vi = T['r_item'][ri].astype(np.int64).reshape(-1, 10)
rep = np.array([np.isin(vi[j], hitem[hoff[e]:hoff[e + 1]]).any() for j, e in enumerate(vev)]); R = np.repeat(rep, 10)
zb = norm.ppf((rankdata(np.load('audit_dl/combo9/x/combo9_va.npy').astype(float).ravel()) - 0.5) / N)
f24 = np.load('work_c5/r101/r101_f24_b14_va.npy').astype(float); r102 = np.load('work_c5/r102_bb_val_tau0.npy').astype(float)
em = lambda v: np.repeat(v.reshape(-1, 10).mean(1), 10)
zw = zb - em(zb); zm = em(zb)
GW = (-0.1, -0.05, -0.02, 0.0, 0.02, 0.05, 0.1, 0.15, 0.2)
def cv(base, cols, grids, label):
    bf = np.array([AUC(y[fold == f], base[fold == f]) for f in range(4)]); d = []; picks = []
    for f in range(4):
        tr = fold != f; best = None
        for gs in np.array(np.meshgrid(*grids)).T.reshape(-1, len(grids)):
            a = AUC(y[tr], base[tr] + sum(g * c[tr] for g, c in zip(gs, cols)))
            if best is None or a > best[0]: best = (a, gs)
        picks.append(np.round(best[1], 3).tolist()); d.append(AUC(y[fold == f], (base + sum(g * c for g, c in zip(best[1], cols)))[fold == f]) - bf[f])
    d = np.array(d); print(f'{label:58s} {d.mean():+.6f} folds {np.round(d*1e5).astype(int)} ({(d>0).sum()}/4) picks {picks}', flush=True)
print(f'val events with a repeat item in the slate: {rep.mean():.3f}')
cv(zb, [zw], [GW], 'g*(z-m) on combo9 alone')
cv(zb + 0.07 * f24, [zw], [GW], 'g*(z-m) on combo9 + 0.07 f24')
cv(zb + 0.02 * r102, [zw], [GW], 'g*(z-m) on combo9 + 0.02 R102')
full = zb + 0.07 * f24 + 0.02 * r102
cv(full, [zw], [GW], 'g*(z-m) on the full stand-in')
cv(full, [zw, zm - zm.mean()], [GW, (-0.1, -0.05, 0.0, 0.05, 0.1)], '2-param: g*(z-m) + h*(m-mean) on the full stand-in')
cv(full, [zw * R, zw * (~R)], [GW, GW], '2-bucket: g_rep*(z-m)*rep + g_fresh*(z-m)*fresh')
# does the within temperature just re-scale f24's within part? arm: full + g*(z-m) + k*(f24 - em(f24))
cv(full, [zw, f24 - em(f24)], [GW, (-0.05, -0.02, 0.0, 0.02, 0.05)], '2-param: g*(z-m) + k*(f24 - f24 event mean)')
# a 'stronger offsets' stand-in (offsets x2) to see if the needed g grows with the between-event injection
cv(zb + 0.14 * f24 + 0.04 * r102, [zw], [GW], 'g*(z-m) on combo9 + 0.14 f24 + 0.04 R102 (offsets x2)')
print(f'[{time.time()-t0:.0f}s] done')
