# R123 pre-check (magpie): event has-click AUC of F24 (event P(any) = sum of raw row p) on the 5,000 val users with the highest
# warm-up share of history clicks vs the rest, per joint+IS warm-up weight. Also within-slate row AUC of the F24 column per group.
import numpy as np
from sklearn.metrics import roc_auc_score as AUC
T0 = 1737331200
Z = np.load('C:/Users/luka/magpie_pool/pool_r6_rg.npz'); ri = Z['va_rowidx']; y = Z['y_va'].astype(int)
T = np.load('data/train.npz'); ev = T['r_ev'][ri][::10]; eu = T['e_user'][ev]; hoff, hts = T['h_off'], T['h_ts']
n = np.diff(hoff)[ev]; w = np.array([(hts[hoff[e]:hoff[e + 1]] < T0).sum() for e in ev]); sh = np.where(n > 0, w / np.maximum(n, 1), 0)
# per user: share at the user's (first) val event; rank users by share then warm-up count
uu, first = np.unique(eu, return_index=True); key = sh[first] + 1e-6 * w[first]
top_u = uu[np.argsort(-key)[:5000]]; g = np.isin(eu, top_u)
print(f'val events {len(ev):,}, users {len(uu):,}; top-5000 group events {g.sum():,}, share mean {sh[g].mean():.3f} vs rest {sh[~g].mean():.3f}; has-click {y.reshape(-1,10).max(1)[g].mean():.3f} vs {y.reshape(-1,10).max(1)[~g].mean():.3f}')
hc = y.reshape(-1, 10).max(1); Y = y.reshape(-1, 10)
D = 'work_c5/r101/'
arms = [('1.0', 'r101_raw_c3.5_p.npy', 'r101_f24_b14_va.npy')] + [(s, f'r101_raw_c3.5_lw{s}_jlw{s}_p.npy', f'r101_f24_b14_lw{s}_jlw{s}_va.npy') for s in ('1.5', '0.7', '0.5', '0.35', '0.2')]
def within(f, m):   # mean per-event AUC over clicked events in group m
    F = f.reshape(-1, 10); ix = np.flatnonzero(m & (hc == 1)); return np.mean([AUC(Y[i], F[i]) for i in ix])
res = {}
for nm, rp, fc in arms:
    p = np.load(D + rp).astype(float).reshape(-1, 10).sum(1); f = np.load(D + fc).astype(float)
    a1, a0 = AUC(hc[g], p[g]), AUC(hc[~g], p[~g]); res[nm] = (a1, a0)
    print(f'w {nm:5s} event has-click AUC top-warm {a1:.4f}  rest {a0:.4f} | within-slate AUC top {within(f, g):.4f} rest {within(f, ~g):.4f} | row AUC all {AUC(y, f):.4f}')
b1, b0 = res['1.0']
for nm in ('1.5', '0.7', '0.5', '0.35', '0.2'):
    d1, d0 = res[nm][0] - b1, res[nm][1] - b0; print(f'w {nm}: top {d1:+.4f} rest {d0:+.4f} -> {"PASS" if d1 >= 0.004 and d0 >= -0.001 else "fail"}')
