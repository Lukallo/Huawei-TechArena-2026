# R154 (magpie): event-level aggregates of the per-user-beta f24 posterior (bu03 / jb015bu03) as EVENT offsets on the stand-in
# (combo9 + 0.02 R102 + g bu03, g fixed 0.09). Columns: P(any) posterior mean (pbar), log max_j p, slate max of the f24 column,
# taste-max of joint-b14 cos (t_b14_max-like control). select {0,1} / confirm {2,3}.
import numpy as np
from sklearn.metrics import roc_auc_score as AUC
from scipy.stats import norm, rankdata
D = 'work_c5/r101/'; Z = np.load('C:/Users/luka/magpie_pool/pool_r6_rg.npz'); ri = Z['va_rowidx']; y = Z['y_va'].astype(int); N = len(y)
T = np.load('data/train.npz'); fold = (T['r_ev'][ri].astype(np.int64) * 2654435761 % 2**32) % 4; S = np.isin(fold, (0, 1)); Cf = ~S
zb = norm.ppf((rankdata(np.load('audit_dl/combo9/x/combo9_va.npy').astype(float).ravel()) - 0.5) / N)
bu = np.load(D + 'r101_f24_b14_bua0.3_jbua0.15_va.npy').astype(float); base = zb + 0.02 * np.load('work_c5/r102_bb_val_tau0.npy').astype(float) + 0.09 * bu
R = lambda a: np.repeat(a, 10); s = lambda v: (v - v.mean()) / v.std()
ev = np.load(D + 'r106_evstats_bua0.3_jbua0.15.npz'); p = np.load(D + 'r101_raw_c3.5_bua0.3_jbua0.15_p.npy').astype(float).reshape(-1, 10)
J = np.load('work_c5/r101/joint_b14.npz'); U, V = J['U'], J['V']; Un = U / (np.linalg.norm(U, axis=1, keepdims=True) + 1e-9)
vu = T['r_user'][ri][::10].astype(np.int64); vi = T['r_item'][ri].astype(np.int64).reshape(-1, 10); cos = np.einsum('nd,nkd->nk', Un[vu], V[vi])
lg = lambda q: np.log(q / (1 - q))
cols = {'pbar logit': lg(np.clip(ev['pbar'], 1e-4, 1 - 1e-4)), 'plug logit': lg(np.clip(ev['plug'], 1e-4, 1 - 1e-4)), 'log max p': np.log(p.max(1)),
        'sd p (posterior var)': np.sqrt(ev['var']), 'max bu col': bu.reshape(-1, 10).max(1), 'taste max b14': cos.max(1), 'taste max - mean': cos.max(1) - cos.mean(1)}
GS = (-0.04, -0.02, -0.01, -0.005, 0.005, 0.01, 0.02, 0.04)
hc = y.reshape(-1, 10).max(1)
for k, v in cols.items():
    x = R(s(v)); g = max((AUC(y[S], base[S] + g_ * x[S]), g_) for g_ in GS)[1]
    ds = AUC(y[S], base[S] + g * x[S]) - AUC(y[S], base[S]); dc = AUC(y[Cf], base[Cf] + g * x[Cf]) - AUC(y[Cf], base[Cf])
    print(f'{k:22s} event has-click AUC {AUC(hc, v):.4f} | g {g:+.3f} select {ds:+.7f} confirm {dc:+.7f}')
# control: base + taste max (B176's t_b14_max analogue) at its selected g, then sd p and plug on top; 300-event bootstrap on confirm
print('--- on base + 0.01 * taste max b14')
b2 = base + 0.01 * R(s(cols['taste max b14'])); cf = np.flatnonzero(Cf).reshape(-1, 10); rng = np.random.default_rng(0)
for k in ('sd p (posterior var)', 'plug logit', 'pbar logit'):
    x = R(s(cols[k])); g = max((AUC(y[S], b2[S] + g_ * x[S]), g_) for g_ in GS)[1]
    ds = AUC(y[S], b2[S] + g * x[S]) - AUC(y[S], b2[S]); dc = AUC(y[Cf], b2[Cf] + g * x[Cf]) - AUC(y[Cf], b2[Cf])
    sa = b2 + g * x; bs = []
    for _ in range(300):
        ix = cf[rng.integers(0, len(cf), len(cf))].ravel(); bs.append(AUC(y[ix], sa[ix]) - AUC(y[ix], b2[ix]))
    bs = np.array(bs); print(f'{k:22s} g {g:+.3f} select {ds:+.7f} confirm {dc:+.7f} conf-boot P {(bs > 0).mean():.2f} p10 {np.percentile(bs, 10):+.7f} | corr with R102 ev {np.corrcoef(cols[k], np.load("work_c5/r102_bb_val_tau0.npy")[::10])[0, 1]:+.2f}')
