import json, numpy as np, pandas as pd
from scipy.special import ndtri
from scipy.stats import rankdata, norm
from sklearn.metrics import roc_auc_score as AUC
I = '/home/user/work/in'; L = lambda f: np.load(f).astype(np.float64).ravel(); z = lambda v: (v - v.mean()) / v.std()
cols = json.load(open('box3_r170_X_columns.json')); names = cols['columns']; held = set(cols['held_at_c4'])
w = np.load('ship_w.npy'); keep = np.array([n not in held for n in names])
print('kept members', keep.sum(), 'of', len(names), '| shipped weight share kept', round(w[keep].sum() / w.sum(), 3))
Z = np.load('/home/user/cdev/adx/pool_rg/pool_r6_rg.npz'); y4 = Z['y_va'].astype(int); ri = Z['va_rowidx']; N4 = len(y4); E4 = N4 // 10
X4 = np.load('box3_r170_X_c4.npy').astype(np.float64); X3r = np.load('box3_r170_X_c3.npy').astype(np.float64); y3 = np.load('/home/user/work/c3/box3_c3_y.npy').astype(int); N3 = len(y3)
X3 = np.column_stack([rankdata(X3r[:, j]) / N3 if keep[j] else np.zeros(N3) for j in range(len(names))])
wb = lambda X, ww: (X * ww).sum(1) / ww.sum(); pr = lambda v, n: ndtri(rankdata(v) / (n + 1))
B4full = pr(wb(X4, w), N4); B4 = pr(wb(X4[:, keep], w[keep]), N4); B3 = pr(wb(X3[:, keep], w[keep]), N3)
RJ = L('box3_P5_a1terms_va.npy') + 0.105 * L('box3_P5_j14cen_va.npy'); OFF = L('box3_P5_off_va.npy')
P5 = L(f'{I}/box2_PROBE_P5_va.npy'); print('repro: max|P5 - (B4full + RJ + OFF)|', np.abs(P5 - B4full - RJ - OFF).max())
em = lambda v: np.repeat(v.reshape(-1, 10).mean(1), 10)
def r95z(p, n): zz = pr(p, n); m = em(zz); return m, zz - m
p4 = L('box5_r95clogit_va.npy'); rv = np.load('box5_r95clogit_Rva.npy'); p4 = p4[pd.Series(np.arange(len(rv)), index=rv).reindex(ri).values.astype(int)]
m4, d4 = r95z(p4, N4); m3, d3 = r95z(L('box5_r95clogit_c3_va.npy'), N3)
O4 = [L(f'{I}/fm_f24_va.npy'), L(f'{I}/box3_r102_va.npy'), L(f'{I}/wolf_w6b_va.npy'), m4, d4]
O3 = [L('box3_f24_c3.npy'), L('box3_r102_c3.npy'), L('wolf_w6b_c3.npy'), m3, d3]
print('OFF repro from parts: max|d|', np.abs(OFF - sum(g * o for g, o in zip([0.07, 0.02, 0.034, 0.147, 0.059], O4))).max())
J64 = L('/home/user/work/jout/jcl_b12_bua0.45_n8_va.npy'); J63 = L('/home/user/work/c3/jules_j6_c3r170.npy')
GSH = [0.07, 0.02, 0.034, 0.147, 0.059]
GR = [np.round(np.arange(0, 0.1401, 0.0025), 4)] * 1 + [np.round(np.arange(0, 0.0601, 0.0025), 4)] + [np.round(np.arange(0, 0.1401, 0.0025), 4)] + [np.round(np.arange(0, 0.3001, 0.005), 4), np.round(np.arange(0, 0.1501, 0.0025), 4)]
GJ = np.round(np.arange(-0.02, 0.0801, 0.0025), 4)
rng = np.random.default_rng(0); S = []
for _ in range(2):
    h = np.repeat(rng.random(E4) < 0.5, 10); S += [h, ~h]
def fit(parts, nO, extra=False):
    """parts: list of (base, offsets list, y) pooled; coordinate ascent 2 passes from shipped g's"""
    g = list(GSH) + ([0.0] if extra else [])
    grids = GR + ([GJ] if extra else [])
    yy = np.concatenate([p[2] for p in parts])
    def score(gg): return np.concatenate([p[0] + sum(gg[i] * p[1][i] for i in range(len(gg))) for p in parts])
    for _ in range(2):
        for j in range(len(g)):
            g[j] = max(grids[j], key=lambda v: AUC(yy, score(g[:j] + [v] + g[j + 1:])))
    return g
def run(arm, use_c3, extra):
    d = []; gs = []; st_c = None; st_r = None
    o4 = O4 + ([J64] if extra else []); o3 = O3 + ([J63] if extra else [])
    ref = B4 + RJ + sum(GSH[i] * O4[i] for i in range(5))
    stc = ref.copy()
    for k, tr in enumerate(S):
        te = ~tr; parts = [(B4[tr] + RJ[tr], [o[tr] for o in o4], y4[tr])]
        if use_c3: parts.append((B3, o3, y3))
        g = fit(parts, len(o4), extra); gs.append(g)
        cand = B4 + RJ + sum(g[i] * o4[i] for i in range(len(g)))
        d.append(AUC(y4[te], cand[te]) - AUC(y4[te], ref[te]))
        if k >= 2: stc[te] = cand[te]
    d = np.array(d); rb = np.random.default_rng(1)
    def prep(s): u, inv = np.unique(s, return_inverse=True); return inv, len(u)
    def wauc(pp, ww):
        inv, m = pp; wp = np.bincount(inv, ww * y4, minlength=m); wn = np.bincount(inv, ww * (1 - y4), minlength=m); cn = np.cumsum(wn) - wn; return ((cn + .5 * wn) * wp).sum() / (wp.sum() * wn.sum())
    pc, prf = prep(stc), prep(ref); bs = np.array([wauc(pc, ww) - wauc(prf, ww) for ww in (np.repeat(np.bincount(rb.integers(0, E4, E4), minlength=E4).astype(float), 10) for _ in range(1000))])
    print(f'ARM {arm}: 4-half {d.mean():+.7f} [{" ".join(f"{v*1e6:.1f}" for v in d)}]e-6 conf {d[2:].mean():+.7f} P {(bs > 0).mean():.3f} | g per half {[[round(float(x), 4) for x in g] for g in gs]}', flush=True)
run('(a) C4-half only', False, False)
run('(b) C3 + C4-half', True, False)
run('(c) C3 + C4-half + J6', True, True)
