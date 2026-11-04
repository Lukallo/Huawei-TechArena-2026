import sys, numpy as np
from scipy.special import ndtri
from sklearn.metrics import roc_auc_score as A
L = lambda f: np.load(f).astype(np.float64).ravel(); z = lambda v: (v - v.mean()) / v.std()
P = '/home/user/work/p10'; D = '/home/user/work/d6'
Zp = np.load('/home/user/cdev/adx/pool_rg/pool_r6_rg.npz'); y = Zp['y_va'].astype(int); ri = Zp['va_rowidx']; N = len(y); E = N // 10
P5 = L('/home/user/work/in/box2_PROBE_P5_va.npy'); Wd = L(f'{P}/vincent_delayw_va.npy'); Wa = L(f'{P}/butch_actw4d_fine_va.npy')
Tz = np.load('/home/user/cdev/data/train.npz'); C4 = 1737331200 + 4 * 86400; dh = (Tz['e_ts'][Tz['r_ev'][ri]] - C4) / 3600.0; tail = (dh >= 66) & (dh < 72)
_nev4 = np.bincount(Tz['e_user'][Tz['e_ts'] < C4].astype(np.int64), minlength=54456); cold = _nev4[Tz['r_user'][ri].astype(np.int64)] <= 2
import numpy as _np
_hu = _np.repeat(Tz['e_user'], _np.diff(Tz['h_off'])); _hm = Tz['h_ts'] < C4
_cl = _np.bincount(Tz['r_user'][(Tz['r_click'] == 1) & (Tz['e_ts'][Tz['r_ev']] < C4)].astype(_np.int64), minlength=54456) + _np.bincount(_hu[_hm].astype(_np.int64), minlength=54456)
mid = (_cl[Tz['r_user'][ri].astype(_np.int64)] >= 2) & (_cl[Tz['r_user'][ri].astype(_np.int64)] <= 4)
G = np.round(np.arange(-0.05, 0.1001, 0.0025), 4)
rng = np.random.default_rng(0); S = []
for _ in range(2):
    h = np.repeat(rng.random(E) < 0.5, 10); S += [h, ~h]
def wauc(yy, s, w):
    o = np.argsort(s, kind='mergesort'); u, inv = np.unique(s[o], return_inverse=True); wp = np.bincount(inv, w[o] * yy[o]); wn = np.bincount(inv, w[o] * (1 - yy[o])); cn = np.cumsum(wn) - wn
    return ((cn + .5 * wn) * wp).sum() / (wp.sum() * wn.sum())
def legs(x, x6):
    out = {k: [] for k in ('val', 'delayW', 'actW', 'tail66-72', 'coldVAL', 'click2-4VAL')}; gs = []; st = P5.copy()
    for k, tr in enumerate(S):
        te = ~tr; g = max(G, key=lambda v: A(y[tr], (P5 + v * x)[tr])); gs.append(float(g)); c = P5 + g * x
        out['val'].append(A(y[te], c[te]) - A(y[te], P5[te])); out['delayW'].append(wauc(y[te], c[te], Wd[te]) - wauc(y[te], P5[te], Wd[te]))
        out['actW'].append(wauc(y[te], c[te], Wa[te]) - wauc(y[te], P5[te], Wa[te])); m = te & tail; out['tail66-72'].append(A(y[m], c[m]) - A(y[m], P5[m])); m = te & cold; out['coldVAL'].append(A(y[m], c[m]) - A(y[m], P5[m])); m = te & mid; out['click2-4VAL'].append(A(y[m], c[m]) - A(y[m], P5[m]))
        if k >= 2: st[te] = c[te]
    rb = np.random.default_rng(1); bs = np.array([wauc(y, st, w) - wauc(y, P5, w) for w in (np.repeat(np.bincount(rb.integers(0, E, E), minlength=E).astype(float), 10) for _ in range(300))])
    # d6
    r6 = np.load(f'{D}/magpie_d6_rows.npy'); y6 = Tz['r_click'][r6].astype(int); E6 = len(y6) // 10
    b0 = ndtri(np.clip(L(f'{D}/box5_d6_base_va.npy'), 1e-7, 1 - 1e-7)); F = [z(L(f'{D}/magpie_d6_f24.npy')), z(L(f'{D}/magpie_d6_r102.npy')), z(L(f'{D}/wolf_w6b_d6.npy'))]
    GA = np.round(np.arange(0, 0.401, 0.02), 3); r6g = np.random.default_rng(0); S6 = []
    for _ in range(2):
        h = np.repeat(r6g.random(E6) < 0.5, 10); S6 += [h, ~h]
    C6 = 1737331200 + 6 * 86400; _nev6 = np.bincount(Tz['e_user'][Tz['e_ts'] < C6].astype(np.int64), minlength=54456); cold6 = _nev6[Tz['r_user'][r6].astype(np.int64)] <= 2
    d6 = []; d6c = []
    for tr in S6:
        te = ~tr; g3 = [0.0] * 3
        for _ in range(2):
            for j in range(3): g3[j] = max(GA, key=lambda v: A(y6[tr], (b0 + sum((v if i == j else g3[i]) * F[i] for i in range(3)))[tr]))
        a = b0 + sum(g3[i] * F[i] for i in range(3)); gx = max(G, key=lambda v: A(y6[tr], (a + v * x6)[tr])); d6.append(A(y6[te], (a + gx * x6)[te]) - A(y6[te], a[te])); mc = te & cold6; d6c.append(A(y6[mc], (a + gx * x6)[mc]) - A(y6[mc], a[mc]))
    out['d6'] = d6; out['coldD6'] = d6c
    return out, gs, (bs > 0).mean()
for nm, fv, f6 in [a.split(',') for a in sys.argv[1:]]:
    out, gs, P = legs(z(L(fv)), z(L(f6)))
    print(f'\n{nm}: g {gs}; val stitched-confirm boot P {P:.3f}; cold share val {cold.mean():.3f}')
    for k, v in out.items(): v = np.array(v) * 1e6; print(f'  {k:10s} {v.mean():+7.1f} [{" ".join(f"{x:+.1f}" for x in v)}]e-6  conf {v[2:].mean():+.1f}', flush=True)
