# R165 (magpie): per-user posterior has-click model relative to the slate's model P(any): has_e ~ sigmoid(off_e + a_u + b_u * xc_e),
# off_e = logit P(any) of the event's slate under the joint-MAP b14 MNL (U, V at the cut; train events < cut only), xc_e = off_e - mean.
# a_u, b_u ~ N(0, sa^2), N(0, sb^2) (EB: sa, sb by marginal ML grid), Newton per user (vectorised 2x2). Val event offset:
#   A = a_u (intercept part, ~R102-like), S = b_u * xc_val (slope part), using f24's posterior-mean P(any) for the val slate.
import numpy as np, os
from sklearn.metrics import roc_auc_score as AUC
from scipy.stats import norm, rankdata
T0, DAY = 1737331200, 86400; C4 = T0 + int(os.environ.get('CUTDAY', 4)) * DAY; NU = 54456
T = np.load('data/train.npz'); J = np.load(os.environ.get('JOINT', 'work_c5/r101/joint_b14.npz')); U, V = J['U'], J['V']; V = V / np.linalg.norm(V, axis=1, keepdims=True)
o = np.argsort(T['r_ev'], kind='stable'); C = T['r_item'][o].reshape(-1, 10).astype(np.int64); Y = T['r_click'][o].reshape(-1, 10); hc = Y.any(1).astype(float)
eu = T['e_user'].astype(np.int64); pe = np.flatnonzero(T['e_ts'] < C4)
z = 14 * np.einsum('ed,ekd->ek', U[eu[pe]], V[C[pe]]); m = np.maximum(z.max(1), 3.5); pany = np.exp(z - m[:, None]).sum(1) / (np.exp(z - m[:, None]).sum(1) + np.exp(3.5 - m))
off = np.log(pany / (1 - pany)); mu = off.mean(); xc = off - mu; h = hc[pe]; u = eu[pe]
def fit(sa, sb, it=12):
    a = np.zeros(NU); b = np.zeros(NU)
    for _ in range(it):
        p = 1 / (1 + np.exp(-(off + a[u] + b[u] * xc))); r = h - p; w = p * (1 - p)
        ga = np.bincount(u, r, NU) - a / sa**2; gb = np.bincount(u, r * xc, NU) - b / sb**2
        haa = np.bincount(u, w, NU) + 1 / sa**2; hbb = np.bincount(u, w * xc**2, NU) + 1 / sb**2; hab = np.bincount(u, w * xc, NU)
        det = haa * hbb - hab**2; a += (hbb * ga - hab * gb) / det; b += (haa * gb - hab * ga) / det
    p = 1 / (1 + np.exp(-(off + a[u] + b[u] * xc))); ll = (h * np.log(p) + (1 - h) * np.log(1 - p)).sum() - 0.5 * ((a / sa)**2).sum() - 0.5 * ((b / sb)**2).sum() - NU * np.log(sa * sb)
    return a, b, ll - 0.5 * np.log(det).sum()
best = max(((fit(sa, sb)[2], sa, sb) for sa in (0.3, 0.5, 0.7, 1.0) for sb in (0.05, 0.15, 0.3, 0.5)), key=lambda t: t[0]); sa, sb = best[1], best[2]
a, b, _ = fit(sa, sb); print(f'EB sa {sa} sb {sb}; mean pany {pany.mean():.3f} vs has-click {h.mean():.3f}; sd(a) {a.std():.3f} sd(b) {b.std():.3f}')
ROWS = os.environ.get('ROWS')
if ROWS: ri = np.load(ROWS); EVS = os.environ['EVSTATS']
else: Z = np.load('C:/Users/luka/magpie_pool/pool_r6_rg.npz'); ri = Z['va_rowidx']; EVS = 'work_c5/r101/r106_evstats.npz'
vev = T['r_ev'][ri][::10]; vu = eu[vev]; pb = np.clip(np.load(EVS)['pbar'], 1e-4, 1 - 1e-4); xv = np.log(pb / (1 - pb)) - mu
A = np.repeat(a[vu], 10); Sl = np.repeat(b[vu] * xv, 10); std = lambda v: (v - v.mean()) / v.std()
out = os.environ.get('OUT')
if out: np.save(out + '_A.npy', std(A).astype(np.float32)); np.save(out + '_S.npy', std(Sl).astype(np.float32)); np.save(out + '_AS.npy', std(A + Sl).astype(np.float32))
if not ROWS:
    y = Z['y_va'].astype(int); N = len(y); fold = (T['r_ev'][ri].astype(np.int64) * 2654435761 % 2**32) % 4; S = np.isin(fold, (0, 1)); Cf = ~S
    zb = norm.ppf((rankdata(np.load('audit_dl/combo9/x/combo9_va.npy').astype(float).ravel()) - 0.5) / N); r102 = np.load('work_c5/r102_bb_val_tau0.npy').astype(float)
    base = zb + 0.02 * r102 + 0.07 * np.load('work_c5/r101/r101_f24_b14_va.npy').astype(float)
    print('corr with R102: A', np.corrcoef(A[::10], r102[::10])[0, 1].round(3), 'S', np.corrcoef(Sl[::10], r102[::10])[0, 1].round(3))
    GS = (-0.03, -0.02, -0.01, -0.005, 0, 0.005, 0.01, 0.02, 0.03)
    for nm, x in (('A intercept', std(A)), ('S slope', std(Sl)), ('A+S', std(A + Sl))):
        gg = max((AUC(y[S], base[S] + g_ * x[S]), g_) for g_ in GS)[1]
        print(f'{nm:12s} g {gg:+.3f} select {AUC(y[S], base[S] + gg * x[S]) - AUC(y[S], base[S]):+.7f} confirm {AUC(y[Cf], base[Cf] + gg * x[Cf]) - AUC(y[Cf], base[Cf]):+.7f}')
