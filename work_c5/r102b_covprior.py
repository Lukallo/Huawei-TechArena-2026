# R102b (magpie): R102 with a COVARIATE prior. Per-user beta-binomial has-click rate whose prior MEAN depends on the user's
# warm-up click count bucket (0 / 1-4 / 5-14 / 15-49 / 50+, warm-up = history clicks < T0) and, per event, whether the scored
# event's own history is empty; prior strength = R102's MoM (9.3 pseudo-events). Bucket means by method of moments on events < C4.
# Screen: SWAP for R102 and ADD over combo9 + 0.07 f24 + 0.02 R102 (stand-in), cross-fit g.
import numpy as np
from sklearn.metrics import roc_auc_score as AUC
from scipy.stats import norm, rankdata
T0, DAY = 1737331200, 86400; C4, NU, NI = T0 + 4 * DAY, 54456, 50000
Z = np.load('C:/Users/luka/magpie_pool/pool_r6_rg.npz'); ri = Z['va_rowidx']; y = Z['y_va'].astype(int); N = len(y)
T = np.load('data/train.npz'); fold = (T['r_ev'][ri].astype(np.int64) * 2654435761 % 2**32) % 4
e_ts, e_user = T['e_ts'], T['e_user'].astype(np.int64); o = np.argsort(T['r_ev'], kind='stable'); hc = T['r_click'][o].reshape(-1, 10).max(1).astype(float)
pre = np.flatnonzero(e_ts < C4); n = np.bincount(e_user[pre], minlength=NU).astype(float); k = np.bincount(e_user[pre], weights=hc[pre], minlength=NU)
hu = np.repeat(e_user, np.diff(T['h_off'])); mw = T['h_ts'] < T0; nw = np.bincount(np.unique(hu[mw] * NI + T['h_item'][mw]) // NI, minlength=NU)
edges = [0, 1, 5, 15, 50, 10**9]; wb = np.digitize(nw, edges[1:-1])
vev = T['r_ev'][ri][::10]; vu = e_user[vev]; empty = np.diff(T['h_off'])[vev] == 0
S = 9.3; r0 = k.sum() / n.sum()
mb = np.array([k[wb == j].sum() / n[wb == j].sum() if n[wb == j].sum() > 0 else r0 for j in range(len(edges) - 1)]); print('users per bucket', np.bincount(wb[np.unique(e_user[pre])], minlength=5), 'val users per bucket', np.bincount(wb[e_user[T['r_ev'][ri][::10]]], minlength=5))
print('prior mean by warm-up bucket 0/1-4/5-14/15-49/50+:', np.round(mb, 4), '| overall', round(r0, 4))
# empty-history scored events: their prior mean from the empirical has-click of empty-history events < C4 per bucket
pe_empty = np.diff(T['h_off'])[pre] == 0
me = k.sum() and (hc[pre][pe_empty].mean() if pe_empty.any() else r0)
print(f'has-click of empty-history events < C4: {me:.4f} (n {pe_empty.sum():,}); val empty-history events {empty.mean():.4f}')
m_u = mb[wb[vu]]; m_u = np.where(empty, me, m_u)
q_cov = (k[vu] + S * m_u) / (n[vu] + S); q_r102 = (k[vu] + S * r0) / (n[vu] + S)
zc = np.repeat(norm.ppf(q_cov), 10); zc = (zc - zc.mean()) / zc.std(); zr = np.repeat(norm.ppf(q_r102), 10); zr = (zr - zr.mean()) / zr.std()
zb = norm.ppf((rankdata(np.load('audit_dl/combo9/x/combo9_va.npy').astype(float).ravel()) - 0.5) / N)
f24 = np.load('work_c5/r101/r101_f24_b14_va.npy').astype(float)
def gate(base, x, gs=(0.005, 0.01, 0.02, 0.03, 0.05)):
    bf = np.array([AUC(y[fold == f], base[fold == f]) for f in range(4)]); d = []
    for f in range(4):
        tr = fold != f; g = max((AUC(y[tr], base[tr] + g_ * x[tr]), g_) for g_ in gs)[1]; d.append(AUC(y[fold == f], base[fold == f] + g * x[fold == f]) - bf[f])
    return np.array(d)
hcv = y.reshape(-1, 10).max(1)
print(f'event has-click AUC: R102 {AUC(hcv, zr[::10]):.4f}, R102b {AUC(hcv, zc[::10]):.4f}; corr {np.corrcoef(zr, zc)[0, 1]:.4f}')
base0 = zb + 0.07 * f24
sw = np.array([AUC(y[fold == f], base0[fold == f] + 0.02 * zc[fold == f]) - AUC(y[fold == f], base0[fold == f] + 0.02 * zr[fold == f]) for f in range(4)])
print(f'SWAP R102b for R102 at g 0.02: {sw.mean():+.6f} folds {np.round(sw * 1e5).astype(int)} ({(sw > 0).sum()}/4)')
d = gate(base0 + 0.02 * zr, zc - zr); print(f'ADD (R102b - R102) over combo9 + f24 + R102: {d.mean():+.6f} folds {np.round(d * 1e5).astype(int)} ({(d > 0).sum()}/4)')
