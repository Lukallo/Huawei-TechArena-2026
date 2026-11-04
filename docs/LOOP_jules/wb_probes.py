import numpy as np
from scipy.special import ndtri
from scipy.stats import rankdata
from sklearn.metrics import roc_auc_score as A
y = np.load('/home/user/cdev/adx/pool_rg/pool_r6_rg.npz')['y_va'].astype(int); N = len(y)
pr = lambda x: ndtri(rankdata(np.asarray(x, np.float64).ravel()) / (len(x) + 1))
L = {k: pr(np.load(f)) for k, f in [('14a', 'box2_combo14a_va.npy'), ('P2', 'box2_PROBE_P2_va.npy'), ('P4', 'box2_PROBE_P4_va.npy'), ('P5', 'box2_PROBE_P5_va.npy'), ('P6', 'box2_PROBE_P6_va.npy'), ('P9', 'box2_PROBE_P9_va.npy')]}
def wb(b, c, y):
    inc = c - b; m = np.repeat(inc.reshape(-1, 10).mean(1), 10); W = inc - m
    a0 = A(y, b); dW = A(y, b + W) - a0; dB = A(y, b + m) - a0; dT = A(y, c) - a0
    return dT, dW, dB, m.var() / inc.var()
for lab, b, c in [('P2-14a (R102)', '14a', 'P2'), ('P4-P2 (r95 split)', 'P2', 'P4'), ('P5-P4 (W6b)', 'P4', 'P5'), ('P6-P5 (s2pt)', 'P5', 'P6'), ('P9-P5', 'P5', 'P9')]:
    dT, dW, dB, sh = wb(L[b], L[c], y)
    print(f'VAL {lab:20s} total {dT*1e6:+7.1f} | within-only {dW*1e6:+7.1f} | between-only {dB*1e6:+7.1f} (e-6) | between share of inc var {sh:.3f}')
