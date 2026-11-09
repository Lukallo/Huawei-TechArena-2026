# R151 confirm-fold bootstrap: JBUA variants vs BUA 0.3 alone (SWAP for f24 on the stand-in, g from select folds {0,1}).
import numpy as np
from sklearn.metrics import roc_auc_score as AUC
from scipy.stats import norm, rankdata
D = 'work_c5/r101/'; Z = np.load('C:/Users/luka/magpie_pool/pool_r6_rg.npz'); ri = Z['va_rowidx']; y = Z['y_va'].astype(int); N = len(y)
T = np.load('data/train.npz'); fold = (T['r_ev'][ri].astype(np.int64) * 2654435761 % 2**32) % 4
zb = norm.ppf((rankdata(np.load('audit_dl/combo9/x/combo9_va.npy').astype(float).ravel()) - 0.5) / N)
b0 = zb + 0.02 * np.load('work_c5/r102_bb_val_tau0.npy').astype(float); S = np.isin(fold, (0, 1))
GS = (0.06, 0.07, 0.08, 0.09, 0.1, 0.11, 0.12)
def sc(nm):
    c = np.load(D + nm).astype(float); g = max((AUC(y[S], b0[S] + g_ * c[S]), g_) for g_ in GS)[1]; return b0 + g * c
cf = np.flatnonzero(~S).reshape(-1, 10); ne = len(cf); rng = np.random.default_rng(0); idx = [rng.integers(0, ne, ne) for _ in range(500)]
ref = sc('r101_f24_b14_bua0.3_va.npy'); f1 = sc('r101_f24_b14_va.npy')
for nm in ('bua0.3_jbua0.15', 'bua0.45_jbua0.15', 'bua0.3_jbua0.3', 'bua0.45_jbua0.3'):
    s = sc(f'r101_f24_b14_{nm}_va.npy'); d = []; d1 = []
    for e in idx:
        ix = cf[e].ravel(); a = AUC(y[ix], s[ix]); d.append(a - AUC(y[ix], ref[ix])); d1.append(a - AUC(y[ix], f1[ix]))
    d, d1 = np.array(d), np.array(d1)
    print(f'{nm:16s} confirm vs BUA0.3: {d.mean():+.7f} P {(d > 0).mean():.3f} p10 {np.percentile(d, 10):+.7f} | vs f24: {d1.mean():+.7f} P {(d1 > 0).mean():.3f}')
