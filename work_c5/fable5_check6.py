# competitor-strength (one-click structure) columns from the blend's own scores, stand-in
import numpy as np
from sklearn.metrics import roc_auc_score as AUC
from scipy.stats import norm, rankdata
Z = np.load('C:/Users/luka/magpie_pool/pool_r6_rg.npz'); y = Z['y_va'].astype(int); N = len(y); ri = Z['va_rowidx']
T = np.load('data/train.npz'); fold = (T['r_ev'][ri].astype(np.int64) * 2654435761 % 2**32) % 4
zb = norm.ppf((rankdata(np.load('audit_dl/combo9/x/combo9_va.npy').astype(float).ravel()) - 0.5) / N)
f24 = np.load('work_c5/r101/r101_f24_b14_va.npy').astype(float); r102 = np.load('work_c5/r102_bb_val_tau0.npy').astype(float)
E = zb.reshape(-1, 10); ex = np.exp(E); tot = ex.sum(1, keepdims=True)
loo_lse = np.log(tot - ex).ravel()                         # strength of the 9 competitors (row-specific)
loo_max = np.where(E == E.max(1, keepdims=True), np.sort(E, 1)[:, -2:-1], E.max(1, keepdims=True)).ravel()   # best competitor
em = lambda v: np.repeat(v.reshape(-1, 10).mean(1), 10)
cols = {'-loo_lse (std)': -(loo_lse - loo_lse.mean()) / loo_lse.std(), '-loo_max (std)': -(loo_max - loo_max.mean()) / loo_max.std(),
        'within part of -loo_lse': -(loo_lse - em(loo_lse)), 'event mean of -loo_lse': -em(loo_lse) + loo_lse.mean(), 'z - m (within shrink control)': zb - em(zb)}
def cv(base, col, label, grid=(-0.2, -0.1, -0.05, -0.02, 0.02, 0.05, 0.1, 0.2)):
    bf = np.array([AUC(y[fold == f], base[fold == f]) for f in range(4)]); d = []; gs = []
    for f in range(4):
        tr = fold != f; g = max((AUC(y[tr], base[tr] + g_ * col[tr]), g_) for g_ in grid)[1]; gs.append(g); d.append(AUC(y[fold == f], (base + g * col)[fold == f]) - bf[f])
    d = np.array(d); print(f'{label:34s} {d.mean():+.6f} folds {np.round(d*1e5).astype(int)} ({(d>0).sum()}/4) g {gs}')
for base, bn in ((zb, 'combo9 alone'), (zb + 0.07 * f24 + 0.02 * r102, 'combo9 + f24 + R102')):
    print(f'--- base {bn}')
    for k, v in cols.items(): cv(base, v, k)
