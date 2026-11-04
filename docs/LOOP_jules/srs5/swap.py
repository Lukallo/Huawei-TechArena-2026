import numpy as np
from scipy.special import ndtri
from scipy.stats import rankdata
from sklearn.metrics import roc_auc_score as A
L = lambda f: np.load(f, allow_pickle=False).astype(np.float64).ravel(); z = lambda v: (v - v.mean()) / v.std(); pr = lambda v: ndtri(rankdata(v) / (len(v) + 1))
Zp = np.load('/home/user/cdev/adx/pool_rg/pool_r6_rg.npz'); y = Zp['y_va'].astype(int); ri = Zp['va_rowidx']; N = len(y); E = N // 10
P5 = L('/home/user/work/in/box2_PROBE_P5_va.npy')
exec(open('/home/user/work/p11c/check.py').read().split("Z = np.load")[0].replace("L = lambda f: np.load(f).astype(np.float64).ravel()", "").replace("'box4_L1", "'/home/user/work/p11c/box4_L1").replace("'jules_cdm", "'/home/user/work/p11c/jules_cdm").replace("'box1c_", "'/home/user/work/p11c/box1c_"))
P11 = P5 + dv; P10 = P5 + 0.025 * L('/home/user/work/p10/box1_j6n16_va.npy')
B = 0.25 * pr(P5) + 1.25 * pr(P11) - 0.5 * pr(P10)
print(f'val AUC: P5 {A(y, P5):.6f}  P11c {A(y, P11):.6f}  P10 {A(y, P10):.6f}  B {A(y, B):.6f}')
L22 = z(L('/home/user/work/l22/ex/data/r8/d6/lev2_L22B30_va.npy')); SR = z(L('ex/data/r8/d6/lev3/lev3_SRS5_va.npy'))
print('corr(SRS5, L22) val', np.corrcoef(SR, L22)[0, 1].round(4))
Wd = L('/home/user/work/p10/vincent_delayw_va.npy'); Wa = L('/home/user/work/p10/butch_actw4d_fine_va.npy')
Tz = np.load('/home/user/cdev/data/train.npz'); C4 = 1737331200 + 4 * 86400; nev = np.bincount(Tz['e_user'][Tz['e_ts'] < C4].astype(np.int64), minlength=54456); cold = nev[Tz['r_user'][ri].astype(np.int64)] <= 2
def wauc(yy, s, w):
    o = np.argsort(s, kind='mergesort'); u, inv = np.unique(s[o], return_inverse=True); wp = np.bincount(inv, w[o] * yy[o]); wn = np.bincount(inv, w[o] * (1 - yy[o])); cn = np.cumsum(wn) - wn
    return ((cn + .5 * wn) * wp).sum() / (wp.sum() * wn.sum())
rng = np.random.default_rng(0); S = []
for _ in range(2):
    h = np.repeat(rng.random(E) < 0.5, 10); S += [h, ~h]
rb = np.random.default_rng(1); W = [np.repeat(np.bincount(rb.integers(0, E, E), minlength=E).astype(float), 10) for _ in range(500)]
def legs(c, ref, tag):
    out = {k: [] for k in ('std', 'delay', 'activity', 'cold')}
    for tr in S:
        te = ~tr; out['std'].append(A(y[te], c[te]) - A(y[te], ref[te])); out['delay'].append(wauc(y[te], c[te], Wd[te]) - wauc(y[te], ref[te], Wd[te]))
        out['activity'].append(wauc(y[te], c[te], Wa[te]) - wauc(y[te], ref[te], Wa[te])); m = te & cold; out['cold'].append(A(y[m], c[m]) - A(y[m], ref[m]))
    bs = np.array([wauc(y, c, w) - wauc(y, ref, w) for w in W])
    print(f'{tag}: full {(A(y, c) - A(y, ref))*1e6:+.1f}e-6, boot P {(bs > 0).mean():.3f}, p10 {np.percentile(bs, 10)*1e6:+.1f}')
    for k, v in out.items(): v = np.array(v) * 1e6; print(f'   {k:9s} {v.mean():+7.1f} [{" ".join(f"{t:+.1f}" for t in v)}]e-6 conf {v[2:].mean():+.1f}')
BL = B + 0.010 * L22
for g in (0.010, 0.015):
    legs(B + g * SR, B, f'SRS5 g {g} vs B'); legs(B + g * SR, BL, f'SWAP SRS5 g {g} vs B+0.010 L22')
    pe = np.random.default_rng(7).permutation(E); cost = A(y, B + g * SR.reshape(E, 10)[pe].ravel()) - A(y, B)
    print(f'   leg5 SRS5 g {g}: measured shuffle cost {cost*1e6:+.1f}e-6 (fleet bar 2kg^2 {2*0.08*g*g*1e6:.1f}e-6)')
# d6: my base (box5_d6_base + f24/R102/W6b refit per half) + 0.010 L22 vs + g SRS5; C2 at -0.010 on base + 0.010 SRS5
D = '/home/user/work/d6'; r6 = np.load(f'{D}/magpie_d6_rows.npy'); y6 = Tz['r_click'][r6].astype(int); E6 = len(y6) // 10
b0 = ndtri(np.clip(L(f'{D}/box5_d6_base_va.npy'), 1e-7, 1 - 1e-7)); F = [z(L(f'{D}/magpie_d6_f24.npy')), z(L(f'{D}/magpie_d6_r102.npy')), z(L(f'{D}/wolf_w6b_d6.npy'))]
L6 = z(L('/home/user/work/l22/ex/data/r8/d6/lev2_L22B30_d6.npy')); S6c = z(L('ex/data/r8/d6/lev3/lev3_SRS5_d6.npy')); C2 = z(L('ex/data/fable5_carry_d6.npy'))
GA = np.round(np.arange(0, 0.401, 0.02), 3); r6g = np.random.default_rng(0); S6 = []
for _ in range(2):
    h = np.repeat(r6g.random(E6) < 0.5, 10); S6 += [h, ~h]
res = {k: [] for k in ('SRS5.010 vs base', 'SRS5.015 vs base', 'SWAP SRS5.010 vs L22.010', 'SWAP SRS5.015 vs L22.010', 'C2 -0.010 on base+SRS5.010')}
for tr in S6:
    te = ~tr; g3 = [0.0] * 3
    for _ in range(2):
        for jj in range(3): g3[jj] = max(GA, key=lambda v: A(y6[tr], (b0 + sum((v if i == jj else g3[i]) * F[i] for i in range(3)))[tr]))
    a = b0 + sum(g3[i] * F[i] for i in range(3)); f = lambda s: A(y6[te], s[te])
    res['SRS5.010 vs base'].append(f(a + 0.010 * S6c) - f(a)); res['SRS5.015 vs base'].append(f(a + 0.015 * S6c) - f(a))
    res['SWAP SRS5.010 vs L22.010'].append(f(a + 0.010 * S6c) - f(a + 0.010 * L6)); res['SWAP SRS5.015 vs L22.010'].append(f(a + 0.015 * S6c) - f(a + 0.010 * L6))
    res['C2 -0.010 on base+SRS5.010'].append(f(a + 0.010 * S6c - 0.010 * C2) - f(a + 0.010 * S6c))
print('D6 (my base, not RAY-d6):')
for k, v in res.items(): v = np.array(v) * 1e6; print(f'   {k:28s} {v.mean():+7.1f} [{" ".join(f"{t:+.1f}" for t in v)}]e-6')
