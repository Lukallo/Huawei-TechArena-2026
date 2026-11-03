# R104 (magpie): user x context has-click LIFT as an event-level probit offset (C9 H1 was absorbed as a GBDT residual; test the
# offset form). For val event e of user u in time bucket tb / day type dt: lift = logit(q_u,ctx) - logit(q_u), both beta-binomial
# shrunk (user rate toward the population, user-ctx rate toward the user's rate, strength m), events < C4 only. Screen: ADD over
# combo9 + 0.07 f24 + 0.02 R102 (the expected combo15 base), cross-fit g.
import numpy as np
from sklearn.metrics import roc_auc_score as AUC
from scipy.stats import norm, rankdata
C4 = 1737331200 + 4 * 86400
Z = np.load('C:/Users/luka/magpie_pool/pool_r6_rg.npz'); ri = Z['va_rowidx']; y = Z['y_va'].astype(int); N = len(y)
T = np.load('data/train.npz'); fold = (T['r_ev'][ri].astype(np.int64) * 2654435761 % 2**32) % 4
zb = norm.ppf((rankdata(np.load('audit_dl/combo9/x/combo9_va.npy').astype(float).ravel()) - 0.5) / N)
f24 = np.load('work_c5/r101/r101_f24_b14_va.npy').astype(float); r102 = np.load('work_c5/r102_bb_val_tau0.npy').astype(float)
base = zb + 0.07 * f24 + 0.02 * r102
def gate(base, x, gs=(0.005, 0.01, 0.02, 0.03, 0.05, 0.07)):
    bf = np.array([AUC(y[fold == f], base[fold == f]) for f in range(4)]); d = []
    for f in range(4):
        tr = fold != f; g = max((AUC(y[tr], base[tr] + g_ * x[tr]), g_) for g_ in gs)[1]; d.append(AUC(y[fold == f], base[fold == f] + g * x[fold == f]) - bf[f])
    return np.array(d)
e_ts, e_user = T['e_ts'], T['e_user'].astype(np.int64); o = np.argsort(T['r_ev'], kind='stable'); hc = T['r_click'][o].reshape(-1, 10).max(1).astype(float)
pre = np.flatnonzero(e_ts < C4); NU = 54456; lg = lambda p: np.log(p / (1 - p))
n = np.bincount(e_user[pre], minlength=NU).astype(float); k = np.bincount(e_user[pre], weights=hc[pre], minlength=NU)
r0 = k.sum() / n.sum(); qu = (k + 9.3 * r0) / (n + 9.3)
vev = T['r_ev'][ri][::10]; vu = e_user[vev]
for nm, ctx in (('time bucket', T['e_tb'].astype(np.int64)), ('day type', T['e_dt'].astype(np.int64)), ('tb x dt', T['e_tb'].astype(np.int64) * 2 + T['e_dt'].astype(np.int64))):
    KC = int(ctx.max()) + 1; key = e_user[pre] * KC + ctx[pre]
    nc = np.bincount(key, minlength=NU * KC).astype(float); kc = np.bincount(key, weights=hc[pre], minlength=NU * KC)
    vk = vu * KC + ctx[vev]
    for m in (3.0, 10.0):
        qc = (kc[vk] + m * qu[vu]) / (nc[vk] + m); lift = np.repeat(lg(qc) - lg(qu[vu]), 10); lift = (lift - lift.mean()) / lift.std()
        d = gate(base, lift); print(f'{nm:12s} m {m:4g}: event has-click AUC of lift {AUC(y.reshape(-1, 10).max(1), lift[::10]):.4f} | ADD {d.mean():+.6f} folds {np.round(d * 1e5).astype(int)} ({(d > 0).sum()}/4)')
