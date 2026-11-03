# R102 (magpie): (D) pre-check on the combo9 stand-in: share of f24's offset gain carried by its EVENT MEAN; then the R102
# column: per-user beta-binomial has-click with delay decay, q_e = (a + sum_e' w hc) / (a + b + sum_e' w), w = exp(-(t_e - t_e')/tau),
# past events e' < cut only; (a, b) = population beta prior fitted (method of moments, users with >= 5 events) on events < cut.
# Event column z_e = probit(q_e), repeated on the event's 10 rows, pool order. Screen: offset over combo9 + 0.07 f24, cross-fit g.
import numpy as np
from sklearn.metrics import roc_auc_score as AUC
from scipy.stats import norm, rankdata
C4 = 1737331200 + 4 * 86400
Z = np.load('C:/Users/luka/magpie_pool/pool_r6_rg.npz'); ri = Z['va_rowidx']; y = Z['y_va'].astype(int); N = len(y)
T = np.load('data/train.npz'); fold = (T['r_ev'][ri].astype(np.int64) * 2654435761 % 2**32) % 4
zb = norm.ppf((rankdata(np.load('audit_dl/combo9/x/combo9_va.npy').astype(float).ravel()) - 0.5) / N)
f24 = np.load('work_c5/r101/r101_f24_b14_va.npy').astype(float)
emean = lambda z: z.reshape(-1, 10).mean(1).repeat(10)
def gate(base, x, gs=(0.01, 0.02, 0.03, 0.05, 0.07, 0.1, 0.15, 0.2)):
    bf = np.array([AUC(y[fold == f], base[fold == f]) for f in range(4)]); d = []
    for f in range(4):
        tr = fold != f; g = max((AUC(y[tr], base[tr] + g_ * x[tr]), g_) for g_ in gs)[1]
        d.append(AUC(y[fold == f], base[fold == f] + g * x[fold == f]) - bf[f])
    return np.array(d)
full = gate(zb, f24); evm = gate(zb, emean(f24))
print(f'(D) f24 full offset over combo9 {full.mean():+.6f}; event-mean-only {evm.mean():+.6f} folds {np.round(evm * 1e5).astype(int)} -> share {evm.mean() / full.mean():.2f}')
# ---- R102 column
r_ev, e_ts, e_user = T['r_ev'], T['e_ts'], T['e_user'].astype(np.int64)
o = np.argsort(r_ev, kind='stable'); Y = T['r_click'][o].reshape(-1, 10); hc = Y.max(1).astype(float)
pre = np.flatnonzero(e_ts < C4); n = np.bincount(e_user[pre], minlength=54456).astype(float); k = np.bincount(e_user[pre], weights=hc[pre], minlength=54456)
ok = n >= 5; r = k[ok] / n[ok]; m_, v_ = r.mean(), r.var() - np.mean(r * (1 - r) / n[ok])
s = m_ * (1 - m_) / max(v_, 1e-4) - 1; a, b = m_ * s, (1 - m_) * s
print(f'beta prior: mean {m_:.4f}, a {a:.2f} b {b:.2f} (prior strength {a + b:.1f} events)')
vev = T['r_ev'][ri][::10]; vu = e_user[vev]; vt = e_ts[vev]
srt = np.argsort(e_user[pre], kind='stable'); pu, pt, ph = e_user[pre][srt], e_ts[pre][srt], hc[pre][srt]; up = np.searchsorted(pu, np.arange(54457))
for tau in (24, 48, 96, 1e9):
    q = np.empty(len(vev))
    for j, (u, t) in enumerate(zip(vu, vt)):
        sl = slice(up[u], up[u + 1]); w = np.exp(-(t - pt[sl]) / 3600. / tau); q[j] = (a + (w * ph[sl]).sum()) / (a + b + w.sum())
    z = np.repeat(norm.ppf(q), 10); np.save(f'work_c5/r102_bb_tau{int(min(tau, 9999))}_va.npy', z.astype(np.float32))
    zs = (z - z.mean()) / z.std(); add = gate(zb + 0.07 * f24, zs)
    res = zs - np.polyval(np.polyfit(emean(f24), zs, 1), emean(f24))      # residualised on f24's event mean
    addr = gate(zb + 0.07 * f24, (res - res.mean()) / res.std())
    print(f'tau {tau:>6g} h: event has-click AUC {AUC(y.reshape(-1, 10).max(1), q):.4f} | ADD over combo9+0.07f24 {add.mean():+.6f} folds {np.round(add * 1e5).astype(int)} | resid-on-f24 {addr.mean():+.6f} folds {np.round(addr * 1e5).astype(int)}')
