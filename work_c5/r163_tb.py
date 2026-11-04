# R163t (magpie): extensions of Fable L1 (item-group x 6-h time-bucket CTR lift). Laptop val screen, stand-in base combo9 + 0.02 R102
# + 0.07 f24, PLUS my L1 reproduction (k-means(20) on joint-b14 V instead of KL-NMF) as control; candidates added on top:
#  (a) item x tb lift shrunk to the group x tb lift; (b) user has-click rate by tb (shrunk to the user's overall rate), event-level;
#  (c) user's dominant item group x tb lift... (= L1 evaluated at the user's own group, event-level). All from rows < C4 (labels) + own slate.
import numpy as np
from sklearn.metrics import roc_auc_score as AUC
from scipy.stats import norm, rankdata
from sklearn.cluster import KMeans
T0, DAY = 1737331200, 86400; C4 = T0 + 4 * DAY
Z = np.load('C:/Users/luka/magpie_pool/pool_r6_rg.npz'); ri = Z['va_rowidx']; y = Z['y_va'].astype(int); N = len(y)
T = np.load('data/train.npz'); fold = (T['r_ev'][ri].astype(np.int64) * 2654435761 % 2**32) % 4; S = np.isin(fold, (0, 1)); Cf = ~S
print('e_tb values', np.unique(T['e_tb']))
V = np.load('work_c5/r101/joint_b14.npz')['V']; grp = KMeans(20, n_init=4, random_state=0).fit_predict(V / (np.linalg.norm(V, axis=1, keepdims=True) + 1e-9))
ev = T['r_ev']; pre = T['e_ts'][ev] < C4; it = T['r_item'].astype(np.int64); cl = T['r_click'].astype(float); tb = T['e_tb'][ev].astype(int); NB = tb.max() + 1
g = grp[it]
def lift_tab(key, nkey, prior_key=None, prior_tab=None, s=200.):
    n = np.bincount(key[pre], minlength=nkey).astype(float); k = np.bincount(key[pre], weights=cl[pre], minlength=nkey)
    base = prior_tab if prior_tab is not None else np.full(nkey, k.sum() / n.sum())
    return (k + s * base) / (n + s)
lg = np.log
# L1-like: group x tb CTR / group CTR
gt = g * NB + tb; q_gt = lift_tab(gt, 20 * NB); q_g = lift_tab(g, 20)
L1 = lg(q_gt[gt[ri]]) - lg(q_g[g[ri]])
# (a) item x tb, shrunk to item CTR x group-tb lift
q_i = lift_tab(it, 50000, prior_tab=q_g[grp]); it_t = it * NB + tb
prior_it = (q_i[np.arange(50000)][:, None] * (q_gt.reshape(20, NB) / q_g[:, None])[grp]).ravel()
q_it = lift_tab(it_t, 50000 * NB, prior_tab=prior_it, s=50.)
A = lg(q_it[it_t[ri]]) - lg(q_i[it[ri]]) - L1                  # item-specific residual over the group lift
# (b) user has-click by tb (event level)
o = np.argsort(ev, kind='stable'); Y = T['r_click'][o].reshape(-1, 10); hc = Y.any(1).astype(float); eu = T['e_user'].astype(np.int64); pe = T['e_ts'] < C4
etb = T['e_tb'].astype(int); ukey = eu * NB + etb
n_u = np.bincount(eu[pe], minlength=54456).astype(float); k_u = np.bincount(eu[pe], weights=hc[pe], minlength=54456); r_u = (k_u + 9.3 * hc[pe].mean()) / (n_u + 9.3)
n_ut = np.bincount(ukey[pe], minlength=54456 * NB).astype(float); k_ut = np.bincount(ukey[pe], weights=hc[pe], minlength=54456 * NB)
vev = ev[ri][::10]; vk = eu[vev] * NB + etb[vev]; r_ut = (k_ut[vk] + 9.3 * r_u[eu[vev]]) / (n_ut[vk] + 9.3)
B = np.repeat(lg(r_ut / (1 - r_ut)) - lg(r_u[eu[vev]] / (1 - r_u[eu[vev]])), 10)
# (c) user's dominant group (clicks < C4) x tb lift, event level
cu = eu[ev][pre & (cl > 0)]; cg = g[pre & (cl > 0)]; dom = np.zeros(54456, int); M = np.zeros((54456, 20)); np.add.at(M, (cu, cg), 1); dom = M.argmax(1); has = M.sum(1) > 0
Cc = np.repeat(np.where(has[eu[vev]], lg(q_gt[dom[eu[vev]] * NB + etb[vev]]) - lg(q_g[dom[eu[vev]]]), 0.), 10)
zb = norm.ppf((rankdata(np.load('audit_dl/combo9/x/combo9_va.npy').astype(float).ravel()) - 0.5) / N)
base = zb + 0.02 * np.load('work_c5/r102_bb_val_tau0.npy').astype(float) + 0.07 * np.load('work_c5/r101/r101_f24_b14_va.npy').astype(float)
GS = (0, 0.1, 0.2, 0.3, 0.4, 0.6, 0.8, 1.0, 1.5, 2.0)
def add(b, x, gs=GS):
    gg = max((AUC(y[S], b[S] + g_ * x[S]), g_) for g_ in gs)[1]
    return gg, AUC(y[S], b[S] + gg * x[S]) - AUC(y[S], b[S]), AUC(y[Cf], b[Cf] + gg * x[Cf]) - AUC(y[Cf], b[Cf])
g1, s1, c1 = add(base, L1); print(f'L1-like (kmeans groups): g {g1} select {s1:+.7f} confirm {c1:+.7f}   [Fable L1 on P7: val +0.000053]')
b1 = base + g1 * L1
for nm, x, gs in (('(a) item x tb resid', A, GS), ('(b) user has-click x tb', B, (-0.1, -0.05, 0, 0.02, 0.05, 0.1, 0.2)), ('(c) dom-group x tb', Cc, GS)):
    gg, s_, c_ = add(b1, x, gs); print(f'{nm:24s} on base+L1: g {gg} select {s_:+.7f} confirm {c_:+.7f} | sd {x.std():.4f}')
