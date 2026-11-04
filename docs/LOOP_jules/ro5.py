import sys, numpy as np
from scipy.special import ndtri
from sklearn.metrics import roc_auc_score as A
sys.argv = ['x']; sys.path.insert(0, '/home/user/work/jules'); import jgate as J
L = lambda n: np.load(n).astype(np.float64).ravel(); z = lambda v: (v - v.mean()) / v.std()
parts = ['taste_r25_x_i_lclk_W', 'taste_r25_x_u_lev_W', 'i_lastclk_x_i_lastclk_E', 'taste_r25_x_u_hc_E', 'taste_b14_x_h_len_W']; g = dict(zip(parts, [0.025, 0.0175, -0.015, -0.015, 0.005]))
GC = np.round(np.arange(0, 0.0801, 0.0025), 4)
def halves(E):
    rng = np.random.default_rng(0); S = []
    for _ in range(2):
        h = np.repeat(rng.random(E) < 0.5, 10); S += [h, ~h]
    return S
def side(sx, y, rest_fn, P):
    """rest_fn(tr) -> rest score (A refit on tr for d6); composite g refit per half; returns per-half test AUC for full and each remove-one"""
    S = halves(len(y) // 10); full = sum(g[p] * P[p] for p in parts); sc = full.std()
    arms = {'full': full / sc}; arms.update({f'-{p}': (full - g[p] * P[p]) / sc for p in parts})
    out = {k: [] for k in arms}; gs = {k: [] for k in arms}
    for tr in S:
        te = ~tr; r = rest_fn(tr)
        for k, c in arms.items():
            gg = max(GC, key=lambda v: A(y[tr], (r + v * c)[tr])); out[k].append(A(y[te], (r + gg * c)[te])); gs[k].append(gg)
    return {k: np.array(v) for k, v in out.items()}, gs
# ---- VAL: P7 rest = P5 + 0.0125 tb14 + 0.0125 ilimp + 0.0175 anti10 - 0.0125 cdm
Pv = {p: L(f'box1c_gA_{p}_va.npy') for p in parts}
restv = J.P5 + 0.0125 * z(L('/home/user/work/in/box2_gE_tb14max_va.npy')) + 0.0125 * z(L('box1c_gA_i_limp_x_i_ctr_W_va.npy')) + 0.0175 * z(L('box1c_anti10_add_va.npy')) - 0.0125 * z(L('/home/user/work/jout/jules_cdm_va.npy'))
ov, gv = side('va', J.y, lambda tr: restv, Pv)
# ---- D6: probit(base) + A (f24, r102, w6b; g's refit per half) + rest of P7 at fixed val g's
T = np.load('/home/user/cdev/data/train.npz'); D = '/home/user/work/d6'; r6 = np.load(f'{D}/magpie_d6_rows.npy'); y6 = T['r_click'][r6].astype(np.int8)
b0 = ndtri(np.clip(L(f'{D}/box5_d6_base_va.npy'), 1e-7, 1 - 1e-7)); Fd = [z(L(f'{D}/magpie_d6_f24.npy')), z(L(f'{D}/magpie_d6_r102.npy')), z(L(f'{D}/wolf_w6b_d6.npy'))]
rest6 = 0.0125 * z(L('box2_tb14max_d6.npy')) + 0.0125 * z(L('box1c_gA_i_limp_x_i_ctr_W_d6.npy')) + 0.0175 * z(L('box1c_anti10_add_d6.npy')) - 0.0125 * z(L('/home/user/work/jout/jules_cdm_meansim_d6.npy'))
GA = np.round(np.arange(0, 0.401, 0.02), 3)
def rA(tr):
    g3 = [0.0] * 3
    for _ in range(2):
        for j in range(3):
            g3[j] = max(GA, key=lambda v: A(y6[tr], (b0 + rest6 + sum((v if i == j else g3[i]) * Fd[i] for i in range(3)))[tr]))
    return b0 + rest6 + sum(g3[i] * Fd[i] for i in range(3))
P6 = {p: L(f'box1c_gA_{p}_d6.npy') for p in parts}
o6, g6 = side('d6', y6, rA, P6)
print('remove-one deltas (arm without the part − full), per house test half, e-6; composite g refit per half')
for p in parts:
    dv = (ov[f'-{p}'] - ov['full']) * 1e6; d6 = (o6[f'-{p}'] - o6['full']) * 1e6
    print(f'{p:26s} VAL {dv.mean():+6.1f} [{" ".join(f"{x:+.1f}" for x in dv)}] | D6 {d6.mean():+6.1f} [{" ".join(f"{x:+.1f}" for x in d6)}] | {"DROP (helps to remove on both)" if dv.mean() > 0 and d6.mean() > 0 else "keep"}')
print('full composite g val', gv['full'], 'd6', g6['full'])
np.save('ro5_res.npy', np.array([ov, o6, gv, g6], dtype=object), allow_pickle=True)
