import numpy as np, pandas as pd
from scipy.stats import rankdata, spearmanr
from scipy.special import ndtri
from sklearn.metrics import roc_auc_score as A
L = lambda f: np.load(f).astype(np.float64).ravel()
G = {'L1': 0.4 * 1.1, 'cdm': -0.0125 * 1.25, 'anti10': 0.01875 * 0.8, 'gF_limpctrW': 0.01625 * 0.45}
SRC = {'L1': ('box4_L1_va.npy', 'box4_L1_ev.npy'), 'cdm': ('jules_cdm_va.npy', 'jules_cdm_ev.npy'), 'anti10': ('box1c_anti10_add_va.npy', 'box1c_anti10_add_ev.npy'), 'gF_limpctrW': ('box1c_gA_i_limp_x_i_ctr_W_va.npy', 'box1c_gA_i_limp_x_i_ctr_W_ev.npy')}
dv = 0; de = 0
for k, g in G.items():
    va, ev = L(SRC[k][0]), L(SRC[k][1])
    if k == 'L1': zv, ze = va, ev
    else:
        m, s = va.mean(), va.std(); zv, ze = (va - m) / s, (ev - m) / s; lo, hi = np.percentile(zv, [0.1, 99.9]); zv, ze = np.clip(zv, lo, hi), np.clip(ze, lo, hi)
    dv = dv + g * zv; de = de + g * ze
Z = np.load('/home/user/cdev/adx/pool_rg/pool_r6_rg.npz'); y = Z['y_va'].astype(int)
P5v = L('/home/user/work/in/box2_PROBE_P5_va.npy'); P11v = P5v + dv
print(f'(b) VAL rebuild: AUC P5 {A(y, P5v):.7f} -> P11c {A(y, P11v):.7f} (in-sample delta {A(y, P11v) - A(y, P5v):+.7f}); increment sd {dv.std():.4f}')
E = np.load('/home/user/cdev/data/eval.npz'); rid = E['r_rowid'].astype(str)
p5 = pd.read_csv('box2_PROBE_P5.csv'); p11 = pd.read_csv('box2_PROBE_P11c_L11_c125.csv')
N = len(p11); v = p11['predicted_probability'].values
ok = dict(rows=N == 529390, header=list(p11.columns) == ['rowid', 'predicted_probability'], no_dup=p11['rowid'].is_unique, rowid_set_eq_eval=set(p11['rowid']) == set(rid), order_eq_P5=(p11['rowid'].values == p5['rowid'].values).all(),
          finite=np.isfinite(v).all(), in_01=((v > 0) & (v < 1)).all(), no_ties=len(np.unique(v)) == N)
print('(c) PRECHECK', ok, '| range', v.min(), v.max())
# (a) eval reconstruction: P5's eval score via quantile mapping of its eval ranks onto P5's val score distribution, + the ev increment
pos = pd.Series(np.arange(len(rid)), index=rid).reindex(p5['rowid'].values).values   # eval.npz row index for each CSV row
r5 = rankdata(p5['predicted_probability'].values) / (N + 1); s5 = np.quantile(P5v, r5)
s11 = s5 + de[pos]
rho = spearmanr(s11, v).correlation; rho0 = spearmanr(p5['predicted_probability'].values, v).correlation
inc_true = ndtri(rankdata(v) / (N + 1)) - ndtri(r5); inc_hat = ndtri(rankdata(s11) / (N + 1)) - ndtri(r5)
print(f'(a) EVAL reconstruction: Spearman(rebuilt, P11c CSV) {rho:.7f} (P5 alone {rho0:.6f}); corr of rank increments over P5 {np.corrcoef(inc_true, inc_hat)[0, 1]:.4f}')
# placebo: wrong L1 weight
s_pl = s5 + (de[pos] - 0.5 * 0.44 * L('box4_L1_ev.npy')[pos]); inc_pl = ndtri(rankdata(s_pl) / (N + 1)) - ndtri(r5)
print(f'    placebo (L1 weight halved): increment corr {np.corrcoef(inc_true, inc_pl)[0, 1]:.4f}')
