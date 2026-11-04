# FABLE6 diag: what does the joint MAP leave on the table? norms of U, V (ball-projected, then re-normalised by the tool),
# their relation to evidence, V spectrum (effective dimension), and the reference stand-in numbers.
import numpy as np, torch, time
from sklearn.metrics import roc_auc_score as AUC
from scipy.stats import norm, rankdata, spearmanr
t0 = time.time()
T0, DAY = 1737331200, 86400; C4 = T0 + 4 * DAY; NU, NI = 54456, 50000
T = np.load('data/train.npz'); T = {k: T[k] for k in T.files}
o = np.argsort(T['r_ev'], kind='stable'); cand = T['r_item'][o].reshape(-1, 10); yev = T['r_click'][o].reshape(-1, 10)
pe = np.flatnonzero(T['e_ts'] < C4); eu = T['e_user'][pe].astype(np.int64)
hu = np.repeat(T['e_user'].astype(np.int64), np.diff(T['h_off'])); m = T['h_ts'] < T0
k = np.unique((hu[m] * NI + T['h_item'][m]) * (1 << 22) + (T['h_ts'][m] - T0 + 30 * DAY) // 60)
wu = k // (NI * (1 << 22)); wi = (k // (1 << 22)) % NI
nev = np.bincount(eu, minlength=NU); nwarm = np.bincount(wu, minlength=NU); nclk = np.bincount(eu, weights=yev[pe].sum(1), minlength=NU)
nimp = np.bincount(cand[pe].ravel(), minlength=NI)
for nm in ('joint_b14', 'joint_b14_jbua0.15'):
    z = np.load(f'work_c5/r101/{nm}.npz'); U, V = z['U'], z['V']
    nu, nv = np.linalg.norm(U, axis=1), np.linalg.norm(V, axis=1)
    print(f'\n== {nm}')
    print('|U| quantiles 1/5/10/25/50/75/90 %:', np.round(np.percentile(nu, [1, 5, 10, 25, 50, 75, 90]), 3), f' share < 0.999: {(nu < 0.999).mean():.3f}, share < 0.9: {(nu < 0.9).mean():.3f}')
    print('|V| quantiles 1/5/10/25/50/75/90 %:', np.round(np.percentile(nv, [1, 5, 10, 25, 50, 75, 90]), 3), f' share < 0.999: {(nv < 0.999).mean():.3f}, share < 0.9: {(nv < 0.9).mean():.3f}')
    for lo, hi in ((0, 1), (1, 3), (3, 6), (6, 12), (12, 25), (25, 60), (60, 10 ** 6)):
        s = (nev >= lo) & (nev < hi)
        if s.sum(): print(f'  nev [{lo},{hi}): users {s.sum():6d}  mean|U| {nu[s].mean():.3f}  share<0.999 {(nu[s] < 0.999).mean():.3f}  p10 {np.percentile(nu[s], 10):.3f}')
    for lo, hi in ((0, 5), (5, 20), (20, 80), (80, 300), (300, 10 ** 7)):
        s = (nimp >= lo) & (nimp < hi)
        if s.sum(): print(f'  nimp [{lo},{hi}): items {s.sum():6d}  mean|V| {nv[s].mean():.3f}  share<0.999 {(nv[s] < 0.999).mean():.3f}  p10 {np.percentile(nv[s], 10):.3f}')
    zz = np.log1p(nev + nwarm); print('  spearman(|U|, log1p nobs) =', round(spearmanr(nu, zz)[0], 3), ' spearman(|U|, click share) =', round(spearmanr(nu[nev > 0], (nclk / np.maximum(nev, 1))[nev > 0])[0], 3))
    Vn = V / np.maximum(nv[:, None], 1e-9); s = np.linalg.svd(Vn - Vn.mean(0), compute_uv=False); print('  V (unit) centred singular values share:', np.round(s ** 2 / (s ** 2).sum(), 3))
    Un = U / np.maximum(nu[:, None], 1e-9); s = np.linalg.svd(Un[nev > 0] - Un[nev > 0].mean(0), compute_uv=False); print('  U (unit, nev>0) centred singular values share:', np.round(s ** 2 / (s ** 2).sum(), 3))
    print('  mean V (unit) resultant length:', round(np.linalg.norm(Vn.mean(0)), 3), ' mean U resultant length:', round(np.linalg.norm(Un[nev > 0].mean(0)), 3))
# reference stand-in numbers
Z = np.load('C:/Users/luka/magpie_pool/pool_r6_rg.npz'); ri = Z['va_rowidx']; y = Z['y_va'].astype(int); N = len(y)
fold = (T['r_ev'][ri].astype(np.int64) * 2654435761 % 2 ** 32) % 4
zb = norm.ppf((rankdata(np.load('audit_dl/combo9/x/combo9_va.npy').astype(float).ravel()) - 0.5) / N)
b0 = zb + 0.02 * np.load('work_c5/r102_bb_val_tau0.npy').astype(float)
D = 'work_c5/r101/'; f1 = np.load(D + 'r101_f24_b14_va.npy').astype(float); f2 = np.load(D + 'r101_f24_b14_bua0.3_jbua0.15_va.npy').astype(float)
GS = (0.06, 0.07, 0.08, 0.09, 0.1, 0.11, 0.12); S = np.isin(fold, (0, 1)); Cf = ~S
def pick(c): return max((AUC(y[S], b0[S] + g * c[S]), g) for g in GS)
rs, gr = pick(f1); rc = AUC(y[Cf], b0[Cf] + gr * f1[Cf]); s2, g2 = pick(f2); c2 = AUC(y[Cf], b0[Cf] + g2 * f2[Cf])
print(f'\nstand-in: plain f24 select {rs:.6f} (g {gr}) confirm {rc:.6f}; bua0.3_jbua0.15 select {s2 - rs:+.7f} confirm {c2 - rc:+.7f} (g {g2}); standalone AUC f24 {AUC(y, f1):.5f} ref {AUC(y, f2):.5f}')
# val users' evidence profile
tu = T['r_user'][ri].astype(np.int64)[::10]; print('val users: share nev==0', round((nev[tu] == 0).mean(), 3), ' median nev', np.median(nev[tu]), ' share nev>=12', round((nev[tu] >= 12).mean(), 3))
print(f'[{time.time() - t0:.0f}s]')
