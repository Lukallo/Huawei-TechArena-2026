import numpy as np
from scipy.special import ndtri
from sklearn.metrics import roc_auc_score as A
T0, DAY = 1737331200, 86400; C4, C6 = T0 + 4 * DAY, T0 + 6 * DAY
std = lambda x: ((x - x.mean()) / x.std()).astype(np.float32); z = lambda v: (v - v.mean()) / v.std()
T = np.load('/home/user/cdev/data/train.npz')
def build(rows, cdm, cut):
    u = T['r_user'][rows].astype(np.int64).reshape(-1, 10)[:, 0]; pe = T['e_ts'] < cut
    nev = np.bincount(T['e_user'][pe].astype(np.int64), minlength=54456); ua = np.log1p(nev[u])[:, None] * np.ones((1, 10))
    c = cdm.astype(np.float64).reshape(-1, 10); p = c * z(ua); p -= p.mean(1, keepdims=True); return std(p.ravel())
ri = np.load('/home/user/cdev/adx/pool_rg/pool_r6_rg.npz')['va_rowidx']
va = build(ri, np.load('/home/user/work/jout/jules_cdm_va.npy'), C4); old = np.load('/home/user/work/jout/cdmx_uact_va.npy'); print('va rebuild == gated', np.abs(va - old).max())
r6 = np.load('magpie_d6_rows.npy'); d6 = build(r6, np.load('/home/user/work/jout/jules_cdm_meansim_d6.npy'), C6)
np.save('jules_cdmx_uact_va.npy', va); np.save('jules_cdmx_uact_d6.npy', d6)
# ---- val ADD on P7 (noswap) base
import sys; sys.argv = ['x']; sys.path.insert(0, '/home/user/work/jules'); import jgate as J
L = lambda n: np.load(n).astype(np.float64).ravel(); G = '/home/user/work/g5'
P7 = J.P5 + 0.0375 * z(L('box1c_gA5comp_dm_va.npy')) + 0.0125 * z(L('/home/user/work/in/box2_gE_tb14max_va.npy')) + 0.0125 * z(L(f'{G}/box1c_gA_i_limp_x_i_ctr_W_va.npy')) \
     + 0.0175 * z(L(f'{G}/box1c_anti10_add_va.npy')) - 0.0125 * z(L('/home/user/work/jout/jules_cdm_va.npy'))
print('P7 in-sample vs P5', round(A(J.y, P7) - A(J.y, J.P5), 7))
J.GR = np.round(np.arange(-0.05, 0.0501, 0.0025), 4); d, gs, st = J.gate(va.astype(np.float64), P7, P7); bs = J.boot(st, P7, 1000)
print(f'VAL  ADD on P7: 4-half {d.mean():+.7f} [{" ".join(f"{v*1e6:.1f}" for v in d)}]e-6 g {[float(v) for v in gs]} sel {d[:2].mean():+.7f} conf {d[2:].mean():+.7f} P {(bs > 0).mean():.3f} p10 {np.percentile(bs, 10):+.7f}', flush=True)
# ---- d6 ADD on box5_d6_base + A (f24 + R102 + W6b), g's per train half
y = T['r_click'][r6].astype(np.int8); n = len(y); E = n // 10
b0 = ndtri(np.clip(L('box5_d6_base_va.npy'), 1e-7, 1 - 1e-7)); F = [z(L('magpie_d6_f24.npy')), z(L('magpie_d6_r102.npy')), z(L('wolf_w6b_d6.npy'))]
x = d6.astype(np.float64); GA = np.round(np.arange(0, 0.401, 0.02), 3); GX = np.round(np.arange(-0.05, 0.0501, 0.0025), 4)
rng = np.random.default_rng(0); S = []
for rep in range(2):
    h = np.repeat(rng.random(E) < 0.5, 10); S += [h, ~h]
dd = []; gg = []; stA = np.zeros(n); stB = np.zeros(n)
for k, tr in enumerate(S):
    te = ~tr; g3 = [0.0, 0.0, 0.0]
    for _ in range(2):
        for j in range(3):
            g3[j] = max(GA, key=lambda v: A(y[tr], (b0 + sum((v if i == j else g3[i]) * F[i] for i in range(3)))[tr]))
    a = b0 + sum(g3[i] * F[i] for i in range(3)); gx = max(GX, key=lambda v: A(y[tr], (a + v * x)[tr]))
    dd.append(A(y[te], (a + gx * x)[te]) - A(y[te], a[te])); gg.append((g3, gx))
    if k >= 2: stA[te] = a[te]; stB[te] = (a + gx * x)[te]
dd = np.array(dd)
rb = np.random.default_rng(1)
def wauc(s, w):
    u_, inv = np.unique(s, return_inverse=True); wp = np.bincount(inv, w * y); wn = np.bincount(inv, w * (1 - y)); cn = np.cumsum(wn) - wn; return ((cn + .5 * wn) * wp).sum() / (wp.sum() * wn.sum())
bs = np.array([wauc(stB, w) - wauc(stA, w) for w in (np.repeat(np.bincount(rb.integers(0, E, E), minlength=E).astype(float), 10) for _ in range(1000))])
print(f'DAY6 ADD on d6_base + A: 4-half {dd.mean():+.7f} [{" ".join(f"{v*1e6:.1f}" for v in dd)}]e-6 g_x {[g[1] for g in gg]} A g {[g[0] for g in gg]} | conf {dd[2:].mean():+.7f} P {(bs > 0).mean():.3f}')
