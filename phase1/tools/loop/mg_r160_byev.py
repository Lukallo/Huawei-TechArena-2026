# R160 (magpie): where does the f24 -> jb015bu03 swap gain on VAL come from, by user evidence (log1p events < C4 + warm-up keys)?
# Stand-in base combo9 + 0.02 R102; g 0.09 fixed both columns; AUC delta computed inside each tercile (rows of that tercile only),
# plus the share of val users per tercile and the same terciles' evidence cut-offs applied to day-6 / eval users.
import numpy as np
from sklearn.metrics import roc_auc_score as AUC
from scipy.stats import norm, rankdata
T0, DAY = 1737331200, 86400
D = 'work_c5/r101/'; Z = np.load('C:/Users/luka/magpie_pool/pool_r6_rg.npz'); ri = Z['va_rowidx']; y = Z['y_va'].astype(int); N = len(y)
T = np.load('data/train.npz'); E = np.load('data/eval.npz')
zb = norm.ppf((rankdata(np.load('audit_dl/combo9/x/combo9_va.npy').astype(float).ravel()) - 0.5) / N); b0 = zb + 0.02 * np.load('work_c5/r102_bb_val_tau0.npy').astype(float)
f24 = np.load(D + 'r101_f24_b14_va.npy').astype(float); jb = np.load(D + 'r101_f24_b14_bua0.3_jbua0.15_va.npy').astype(float)
def evidence(cut, hist_users=None):
    pe = T['e_ts'] < cut; n = np.bincount(T['e_user'][pe], minlength=54456).astype(float)
    hu = np.repeat(T['e_user'].astype(np.int64), np.diff(T['h_off'])); m = T['h_ts'] < T0
    k = np.unique((hu[m] * 50000 + T['h_item'][m]) * (1 << 22) + (T['h_ts'][m] - T0 + 30 * DAY) // 60); w = np.bincount(k // (50000 * (1 << 22)), minlength=54456)
    return np.log1p(n + w)
ev4 = evidence(T0 + 4 * DAY); vu = T['r_user'][ri][::10].astype(np.int64); x = ev4[vu]; q = np.quantile(x, [1 / 3, 2 / 3])
grp = np.repeat(np.digitize(x, q), 10)
for gI, nm in enumerate(('light', 'mid', 'heavy')):
    m = grp == gI; d = AUC(y[m], b0[m] + 0.09 * jb[m]) - AUC(y[m], b0[m] + 0.09 * f24[m])
    print(f'{nm:6s} (log-evidence {x[np.repeat(np.digitize(x, q), 1) == gI].min():.2f}..{x[np.digitize(x, q) == gI].max():.2f}): swap delta inside tercile {d:+.6f}')
d = AUC(y, b0 + 0.09 * jb) - AUC(y, b0 + 0.09 * f24); print(f'all: swap delta {d:+.6f}')
ev6 = evidence(T0 + 6 * DAY); u6 = T['r_user'][np.load('docs/LOOP_magpie/out/magpie_d6_rows.npy')][::10].astype(np.int64)
ev7 = evidence(T0 + 7 * DAY); u7 = E['e_user'].astype(np.int64)
for nm, xx in (('val (C4)', x), ('day 6 (C6)', ev6[u6]), ('eval (C7)', ev7[u7])):
    print(f'{nm:10s} share in val terciles light / mid / heavy: {np.round(np.bincount(np.digitize(xx, q), minlength=3) / len(xx), 3)}; median log-evidence {np.median(xx):.2f}')
