# cohort check of the R101 columns: AUC delta of base + 0.07*col vs base, on light-history / new users vs the rest
import numpy as np
from sklearn.metrics import roc_auc_score as AUC
from scipy.stats import norm, rankdata
Z = np.load('C:/Users/luka/magpie_pool/pool_r6_rg.npz'); ri = Z['va_rowidx']; y = Z['y_va'].astype(int); N = len(y)
T = np.load('data/train.npz'); ev = T['r_ev'][ri]; hl = np.diff(T['h_off'])[ev]
b = np.load('audit_dl/combo9/x/combo9_va.npy').astype(float).ravel(); zb = norm.ppf((rankdata(b) - 0.5) / N)
cols = {a: np.load(f'work_c5/r101/r101_{a}_b14_va.npy').astype(float) for a in ('f24', 'shr5', 'shr20', 'cuI', 'cu0.6', 'cold5')}
for nm, m in (('h_len 0', hl == 0), ('h_len 1-4', (hl >= 1) & (hl <= 4)), ('h_len 5-19', (hl >= 5) & (hl < 20)), ('h_len 20', hl >= 20)):
    base = AUC(y[m], zb[m])
    print(f'{nm:10s} rows {m.sum():7,d} | ' + ' '.join(f'{a} {AUC(y[m], zb[m] + 0.07 * c[m]) - base:+.5f}' for a, c in cols.items()))
