# R107 (magpie): time-based click rate per user: rate_u = (clicks_<cut + a) / (days_active + b), days_active = (t_event - t_first)/86400
# (t_first = the user's earliest known timestamp: history click or event, < cut); gamma-Poisson prior by method of moments on users
# with >= 2 days of activity. Event column z_e = log(rate) (a rate can exceed 1, so log, not probit), std-ed, same on 10 rows.
# Filter: corr with R102's event value; stop if >= 0.85. Else ADD over combo9 + 0.07 f24 + 0.02 R102 (stand-in), cross-fit g.
import numpy as np
from sklearn.metrics import roc_auc_score as AUC
from scipy.stats import norm, rankdata
C4, NU, NI = 1737331200 + 4 * 86400, 54456, 50000
Z = np.load('C:/Users/luka/magpie_pool/pool_r6_rg.npz'); ri = Z['va_rowidx']; y = Z['y_va'].astype(int); N = len(y)
T = np.load('data/train.npz'); fold = (T['r_ev'][ri].astype(np.int64) * 2654435761 % 2**32) % 4
e_ts, e_user = T['e_ts'], T['e_user'].astype(np.int64); r_ev = T['r_ev']
hu = np.repeat(e_user, np.diff(T['h_off'])); ok = T['h_ts'] < C4
pre_ev = e_ts < C4; ck = pre_ev[r_ev] & (T['r_click'] == 1)
key = np.union1d(np.unique(hu[ok] * NI + T['h_item'][ok]), np.unique(T['r_user'][ck].astype(np.int64) * NI + T['r_item'][ck]))
clicks = np.bincount(key // NI, minlength=NU).astype(float)
tfirst = np.full(NU, np.iinfo(np.int64).max); np.minimum.at(tfirst, hu[ok], T['h_ts'][ok]); np.minimum.at(tfirst, e_user[pre_ev], e_ts[pre_ev])
vev = r_ev[ri][::10]; vu = e_user[vev]; vt = e_ts[vev]
days = np.where(tfirst[vu] < np.iinfo(np.int64).max, (vt - tfirst[vu]) / 86400., 0.0)
# MoM gamma prior on per-day rate from users with >= 2 days (computed at the val event times)
m = days >= 2; r = clicks[vu][m] / days[m]; mu, var = r.mean(), r.var() - np.mean(r / days[m])
bprior = mu / max(var, 1e-3); aprior = mu * bprior
rate = (clicks[vu] + aprior) / (days + bprior)
print(f'prior a {aprior:.2f} b {bprior:.2f} days (mean rate {mu:.2f} clicks/day); median days active {np.median(days):.1f}')
z = np.log(rate); zr = (z - z.mean()) / z.std()
r102 = np.load('work_c5/r102_bb_val_tau0.npy').astype(float)[::10]
c = np.corrcoef(zr, r102)[0, 1]; hc = y.reshape(-1, 10).max(1)
print(f'corr with R102 event value {c:+.3f} (stop if >= 0.85); event has-click AUC {AUC(hc, zr):.4f} (R102 {AUC(hc, r102):.4f})')
if abs(c) < 0.85:
    zb = norm.ppf((rankdata(np.load('audit_dl/combo9/x/combo9_va.npy').astype(float).ravel()) - 0.5) / N)
    f24 = np.load('work_c5/r101/r101_f24_b14_va.npy').astype(float); base = zb + 0.07 * f24 + 0.02 * np.repeat(r102, 10)
    x = np.repeat(zr, 10); bf = np.array([AUC(y[fold == f], base[fold == f]) for f in range(4)]); d = []
    for f in range(4):
        tr = fold != f; g = max((AUC(y[tr], base[tr] + g_ * x[tr]), g_) for g_ in (-0.03, -0.02, -0.01, -0.005, 0.005, 0.01, 0.02, 0.03))[1]
        d.append(AUC(y[fold == f], base[fold == f] + g * x[fold == f]) - bf[f])
    d = np.array(d); print(f'ADD over combo9 + 0.07 f24 + 0.02 R102: {d.mean():+.6f} folds {np.round(d * 1e5).astype(int)} ({(d > 0).sum()}/4)')
