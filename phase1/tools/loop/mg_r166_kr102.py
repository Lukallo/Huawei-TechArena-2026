# R166 (magpie): kernel R102 = user's has-click rate over pre-cut events, weighted by slate similarity to the scored slate:
# w_e = exp(kap * cos(mean V of slate e, mean V of the scored slate)), weighted beta-binomial shrunk to the user's plain R102 rate;
# offset = logit(q_kernel) - logit(q_plain) (event level). Val stand-in screen (combo9 + 0.02 R102 + 0.07 f24), select / confirm.
import numpy as np
from sklearn.metrics import roc_auc_score as AUC
from scipy.stats import norm, rankdata
T0, DAY = 1737331200, 86400; C4 = T0 + 4 * DAY; NU = 54456
T = np.load('data/train.npz'); V = np.load('work_c5/r101/joint_b14.npz')['V']; V = V / np.linalg.norm(V, axis=1, keepdims=True)
o = np.argsort(T['r_ev'], kind='stable'); C = T['r_item'][o].reshape(-1, 10).astype(np.int64); hc = T['r_click'][o].reshape(-1, 10).any(1).astype(float)
eu = T['e_user'].astype(np.int64); pe = np.flatnonzero(T['e_ts'] < C4)
M = V[C].mean(1); M /= np.linalg.norm(M, axis=1, keepdims=True)
Z = np.load('C:/Users/luka/magpie_pool/pool_r6_rg.npz'); ri = Z['va_rowidx']; y = Z['y_va'].astype(int); N = len(y)
vev = T['r_ev'][ri][::10]; vu = eu[vev]; vix = np.full(NU, -1); vix[vu] = np.arange(len(vu))
sel = pe[vix[eu[pe]] >= 0]; k_ = vix[eu[sel]]; cs = np.einsum('nd,nd->n', M[sel], M[vev][k_])
r0 = hc[pe].mean(); n_u = np.bincount(eu[pe], minlength=NU).astype(float); c_u = np.bincount(eu[pe], weights=hc[pe], minlength=NU); q_u = (c_u + 9.3 * r0) / (n_u + 9.3)
lg = lambda p: np.log(p / (1 - p))
print(f'pairs {len(sel):,}; cos(slate, val slate) mean {cs.mean():.3f} sd {cs.std():.3f}')
fold = (T['r_ev'][ri].astype(np.int64) * 2654435761 % 2**32) % 4; S = np.isin(fold, (0, 1)); Cf = ~S
zb = norm.ppf((rankdata(np.load('audit_dl/combo9/x/combo9_va.npy').astype(float).ravel()) - 0.5) / N); r102 = np.load('work_c5/r102_bb_val_tau0.npy').astype(float)
base = zb + 0.02 * r102 + 0.07 * np.load('work_c5/r101/r101_f24_b14_va.npy').astype(float); GS = (-0.02, -0.01, -0.005, 0, 0.005, 0.01, 0.02, 0.03)
for kap in (2, 5, 10):
    for s_ in (3, 9.3):
        w = np.exp(kap * (cs - 1)); W = np.bincount(k_, w, len(vu)); K = np.bincount(k_, w * hc[sel], len(vu)); q0 = q_u[vu]
        qk = (K + s_ * q0) / (W + s_); x = np.repeat(lg(qk) - lg(q0), 10); x = (x - x.mean()) / (x.std() + 1e-12)
        gg = max((AUC(y[S], base[S] + g_ * x[S]), g_) for g_ in GS)[1]
        print(f'kap {kap:2d} s {s_:4.1f}: corr(x, R102) {np.corrcoef(x[::10], r102[::10])[0, 1]:+.3f} | g {gg:+.3f} select {AUC(y[S], base[S] + gg * x[S]) - AUC(y[S], base[S]):+.7f} confirm {AUC(y[Cf], base[Cf] + gg * x[Cf]) - AUC(y[Cf], base[Cf]):+.7f}')
