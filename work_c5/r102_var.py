# R102 variants on the combo9 stand-in: prior strength x0.5 / x1 / x2 / x4, and stacking with R101 c4.5 tau48 f24.
import numpy as np
from sklearn.metrics import roc_auc_score as AUC
from scipy.stats import norm, rankdata
C4 = 1737331200 + 4 * 86400
Z = np.load('C:/Users/luka/magpie_pool/pool_r6_rg.npz'); ri = Z['va_rowidx']; y = Z['y_va'].astype(int); N = len(y)
T = np.load('data/train.npz'); fold = (T['r_ev'][ri].astype(np.int64) * 2654435761 % 2**32) % 4
zb = norm.ppf((rankdata(np.load('audit_dl/combo9/x/combo9_va.npy').astype(float).ravel()) - 0.5) / N)
f24 = np.load('work_c5/r101/r101_f24_b14_va.npy').astype(float); tau = np.load('work_c5/r101/r101_f24_b14_c4.5_tau48_va.npy').astype(float)
def gate(base, x, gs=(0.01, 0.02, 0.03, 0.05, 0.07, 0.1, 0.15)):
    bf = np.array([AUC(y[fold == f], base[fold == f]) for f in range(4)]); d = []; gg = []
    for f in range(4):
        tr = fold != f; g = max((AUC(y[tr], base[tr] + g_ * x[tr]), g_) for g_ in gs)[1]; gg.append(g)
        d.append(AUC(y[fold == f], base[fold == f] + g * x[fold == f]) - bf[f])
    return np.array(d), np.median(gg)
e_ts, e_user = T['e_ts'], T['e_user'].astype(np.int64); o = np.argsort(T['r_ev'], kind='stable'); hc = T['r_click'][o].reshape(-1, 10).max(1).astype(float)
pre = np.flatnonzero(e_ts < C4); n = np.bincount(e_user[pre], minlength=54456).astype(float); k = np.bincount(e_user[pre], weights=hc[pre], minlength=54456)
m_ = k.sum() / n.sum(); vu = e_user[T['r_ev'][ri][::10]]
for mult in (0.5, 1, 2, 4):
    a, b = 5.85 * mult, 3.44 * mult; q = (a + k[vu]) / (a + b + n[vu]); z = np.repeat(norm.ppf(q), 10); z = (z - z.mean()) / z.std()
    d, g = gate(zb + 0.07 * f24, z); print(f'prior strength x{mult:<4g} ({a + b:5.1f} ev): ADD over combo9+0.07 f24 {d.mean():+.6f} folds {np.round(d * 1e5).astype(int)} g {g}')
z = np.load('work_c5/r102_bb_val_tau0.npy').astype(float)
d, g = gate(zb + 0.07 * tau, z); print(f'R102 over combo9 + 0.07 tau48c4.5 (stacked with R101): {d.mean():+.6f} folds {np.round(d * 1e5).astype(int)} g {g}')
d, g = gate(zb + 0.07 * f24 + 0.03 * z, tau - f24); print(f'R101 swap increment over combo9 + 0.07 f24 + 0.03 R102: {d.mean():+.6f} folds {np.round(d * 1e5).astype(int)}')
