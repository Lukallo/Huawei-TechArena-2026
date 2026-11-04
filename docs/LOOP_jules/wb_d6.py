import numpy as np
from scipy.special import ndtri
from sklearn.metrics import roc_auc_score as A
D = '/home/user/work/d6'; G = '/home/user/work/g5'; O = '/home/user/work/jout'
L = lambda n: np.load(n).astype(np.float64).ravel(); z = lambda v: (v - v.mean()) / v.std()
T = np.load('/home/user/cdev/data/train.npz'); r6 = np.load(f'{D}/magpie_d6_rows.npy'); y = T['r_click'][r6].astype(int)
b0 = ndtri(np.clip(L(f'{D}/box5_d6_base_va.npy'), 1e-7, 1 - 1e-7)); f24 = z(L(f'{D}/magpie_d6_f24.npy'))
gf = max(np.arange(0, 0.41, 0.02), key=lambda g: A(y, b0 + g * f24)); base = b0 + gf * f24; print('d6 base: probit(d6_base) +', round(gf, 2), 'f24 (in-sample g)')
def wb(b, inc):
    m = np.repeat(inc.reshape(-1, 10).mean(1), 10); W = inc - m; a0 = A(y, b)
    return (A(y, b + inc) - a0) * 1e6, (A(y, b + W) - a0) * 1e6, (A(y, b + m) - a0) * 1e6, m.var() / inc.var()
steps = [('+0.02 R102', 0.02 * z(L(f'{D}/magpie_d6_r102.npy'))), ('+0.034 W6b', 0.034 * z(L(f'{D}/wolf_w6b_d6.npy'))),
         ('+P7 set (gA5c,tb14,ilimp,anti10,cdm)', 0.0375 * z(sum(g * L(f'{G}/box1c_gA_{p}_d6.npy') for p, g in [('taste_r25_x_i_lclk_W', .025), ('taste_r25_x_u_lev_W', .0175), ('i_lastclk_x_i_lastclk_E', -.015), ('taste_r25_x_u_hc_E', -.015), ('taste_b14_x_h_len_W', .005)]))
          + 0.0125 * z(L(f'{G}/box2_tb14max_d6.npy')) + 0.0125 * z(L(f'{G}/box1c_gA_i_limp_x_i_ctr_W_d6.npy')) + 0.0175 * z(L(f'{G}/box1c_anti10_add_d6.npy')) - 0.0125 * z(L(f'{O}/jules_cdm_meansim_d6.npy')))]
b = base.copy()
for nm, inc in steps:
    t, w, bb, sh = wb(b, inc); print(f'D6  {nm:38s} total {t:+7.1f} | within-only {w:+7.1f} | between-only {bb:+7.1f} (e-6) | between share of inc var {sh:.3f}'); b = b + inc
