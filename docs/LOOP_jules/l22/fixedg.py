import numpy as np
from scipy.special import ndtri
from sklearn.metrics import roc_auc_score as A
L = lambda f: np.load(f, allow_pickle=False).astype(np.float64).ravel(); z = lambda v: (v - v.mean()) / v.std()
g = 0.010
Zp = np.load('/home/user/cdev/adx/pool_rg/pool_r6_rg.npz'); y = Zp['y_va'].astype(int); ri = Zp['va_rowidx']; N = len(y); E = N // 10
RAY = L('/home/user/work/r184/RAY_va.npy'); x = z(L('ex/data/r8/d6/lev2_L22B30_va.npy')); Wd = L('/home/user/work/p10/vincent_delayw_va.npy'); Wa = L('/home/user/work/p10/butch_actw4d_fine_va.npy')
Tz = np.load('/home/user/cdev/data/train.npz'); C4 = 1737331200 + 4 * 86400; nev = np.bincount(Tz['e_user'][Tz['e_ts'] < C4].astype(np.int64), minlength=54456); cold = nev[Tz['r_user'][ri].astype(np.int64)] <= 2
def wauc(yy, s, w):
    o = np.argsort(s, kind='mergesort'); u, inv = np.unique(s[o], return_inverse=True); wp = np.bincount(inv, w[o] * yy[o]); wn = np.bincount(inv, w[o] * (1 - yy[o])); cn = np.cumsum(wn) - wn
    return ((cn + .5 * wn) * wp).sum() / (wp.sum() * wn.sum())
rng = np.random.default_rng(0); S = []
for _ in range(2):
    h = np.repeat(rng.random(E) < 0.5, 10); S += [h, ~h]
c = RAY + g * x; res = {k: [] for k in ('std', 'delay', 'activity', 'cold')}
for tr in S:
    te = ~tr
    res['std'].append(A(y[te], c[te]) - A(y[te], RAY[te])); res['delay'].append(wauc(y[te], c[te], Wd[te]) - wauc(y[te], RAY[te], Wd[te]))
    res['activity'].append(wauc(y[te], c[te], Wa[te]) - wauc(y[te], RAY[te], Wa[te])); m = te & cold; res['cold'].append(A(y[m], c[m]) - A(y[m], RAY[m]))
rb = np.random.default_rng(1); ws = [np.repeat(np.bincount(rb.integers(0, E, E), minlength=E).astype(float), 10) for _ in range(1000)]
bs = np.array([wauc(y, c, w) - wauc(y, RAY, w) for w in ws[:500]])
full = A(y, c) - A(y, RAY)
# shuffle cost: same column permuted across events (keeps marginal, kills signal)
pe = np.random.default_rng(7).permutation(E); xs = x.reshape(E, 10)[pe].ravel(); cost = A(y, RAY + g * xs) - A(y, RAY)
print(f'L22B30 on RAY at FIXED g {g}: full-val {full*1e6:+.1f}e-6; boot P(>0) {(bs > 0).mean():.3f}, p10 {np.percentile(bs, 10)*1e6:+.1f}e-6')
for k, v in res.items(): v = np.array(v) * 1e6; print(f'  {k:9s} 4-half {v.mean():+7.1f} [{" ".join(f"{t:+.1f}" for t in v)}]e-6 conf {v[2:].mean():+.1f}')
print(f'  leg5: shuffled-column cost {cost*1e6:+.1f}e-6 (bar 2kg^2 = {2*0.08*g*g*1e6:.1f}e-6); net full-val {full*1e6:+.1f}e-6')
# d6: my base = probit(box5_d6_base) + f24 + R102 + W6b (refit per d6 half), column at FIXED g
D = '/home/user/work/d6'; r6 = np.load(f'{D}/magpie_d6_rows.npy'); y6 = Tz['r_click'][r6].astype(int); E6 = len(y6) // 10
b0 = ndtri(np.clip(L(f'{D}/box5_d6_base_va.npy'), 1e-7, 1 - 1e-7)); F = [z(L(f'{D}/magpie_d6_f24.npy')), z(L(f'{D}/magpie_d6_r102.npy')), z(L(f'{D}/wolf_w6b_d6.npy'))]; x6 = z(L('ex/data/r8/d6/lev2_L22B30_d6.npy'))
GA = np.round(np.arange(0, 0.401, 0.02), 3); r6g = np.random.default_rng(0); S6 = []
for _ in range(2):
    h = np.repeat(r6g.random(E6) < 0.5, 10); S6 += [h, ~h]
d6 = []
for tr in S6:
    te = ~tr; g3 = [0.0] * 3
    for _ in range(2):
        for jj in range(3): g3[jj] = max(GA, key=lambda v: A(y6[tr], (b0 + sum((v if i == jj else g3[i]) * F[i] for i in range(3)))[tr]))
    a = b0 + sum(g3[i] * F[i] for i in range(3)); d6.append(A(y6[te], (a + g * x6)[te]) - A(y6[te], a[te]))
d6 = np.array(d6) * 1e6; print(f'  d6 (my base: d6_base + f24/R102/W6b refit; NOT RAY-d6) 4-half {d6.mean():+.1f} [{" ".join(f"{t:+.1f}" for t in d6)}]e-6')
