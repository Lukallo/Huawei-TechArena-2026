#!/usr/bin/env python3
"""jules gate: base = P5 val side (pool order). Arms ADD (P5 + g z), SWAPW (P5 - 0.034 W6b + g z), SWAPF (P5 - 0.07 f24 + g z).
House halves: rng(0), 2 reps x (h, ~h) -> test halves 0..3 (g picked on the complementary train half). Select halves {0,1},
confirm {2,3}; confirm bootstrap = 1000 event resamples of the rep-1 stitched (honest) score vs base.
usage: python jgate.py col_va.npy [col2_va.npy ...]   (ARMS=ADD,SWAPW,SWAPF)"""
import os, sys, numpy as np
from sklearn.metrics import roc_auc_score as AUC
I = '/home/user/work/in'
Z = np.load('/home/user/cdev/adx/pool_rg/pool_r6_rg.npz'); y = Z['y_va'].astype(np.int8); N = len(y); E = N // 10
P5 = np.load(f'{I}/box2_PROBE_P5_va.npy').astype(np.float64).ravel()
W = np.load(f'{I}/wolf_w6b_va.npy').astype(np.float64).ravel(); F = np.load(f'{I}/fm_f24_va.npy').astype(np.float64).ravel()
BU3 = np.load(f'{I}/magpie_f24bu03_va.npy').astype(np.float64).ravel(); BU3 = (BU3 - BU3.mean()) / BU3.std()
B176 = np.load(f'{I}/box3_B176_va.npy').astype(np.float64).ravel()
_sd = lambda f: (lambda v: (v - v.mean()) / v.std())(np.load(f).astype(np.float64).ravel())
FA = B176 - 0.02 * _sd(f'{I}/vincent_slateatt_va.npy') + 0.0175 * _sd(f'{I}/box1_r153anti10_add_va.npy')
if os.path.exists(f'{I}/box3_FINALa10_va.npy'): FA = np.load(f'{I}/box3_FINALa10_va.npy').astype(np.float64).ravel(); print('using box3 FINALa10')
BASES = {'FA': FA, 'B176': B176, 'ADDR': P5 - 0.07 * F + 0.085 * BU3, 'REPWR': P5 - 0.07 * F + 0.085 * BU3 - 0.034 * W, 'ADD': P5, 'SWAPW': P5 - 0.034 * W, 'SWAPF': P5 - 0.07 * F, 'REPW': P5 - 0.034 * W, 'REPF': P5 - 0.07 * F}  # REP*: delta vs P5 itself
GR = np.round(np.arange(float(os.environ.get('GLO', 0)), 0.1401, 0.005), 3)
rng = np.random.default_rng(0); S = []
for rep in range(2):
    h = np.repeat(rng.random(E) < 0.5, 10); S += [h, ~h]
rb = np.random.default_rng(1); BI = [rb.integers(0, E, E) for _ in range(1000)]
fauc = AUC
def prep(s):
    u, inv = np.unique(s, return_inverse=True); return inv, len(u)
def wauc(pr, w):
    inv, m = pr; wp = np.bincount(inv, w * y, minlength=m); wn = np.bincount(inv, w * (1 - y), minlength=m); cn = np.cumsum(wn) - wn
    return float(((cn + 0.5 * wn) * wp).sum() / (wp.sum() * wn.sum()))
def gate(z, base, ref):
    d = []; gs = []; st = ref.copy()
    for k, tr in enumerate(S):
        te = ~tr; yt = y[tr]; bt = base[tr]; zt = z[tr]
        a = [fauc(yt, bt + g * zt) for g in GR]; g = GR[int(np.argmax(a))]; gs.append(g)
        d.append(fauc(y[te], base[te] + g * z[te]) - fauc(y[te], ref[te]))
        if k >= 2: st[te] = (base + g * z)[te]
    return np.array(d), gs, st
def boot(st, base, n=1000):
    out = []; ps, pb = prep(st), prep(base)
    for b in BI[:n]:
        w = np.repeat(np.bincount(b, minlength=E).astype(float), 10); out.append(wauc(ps, w) - wauc(pb, w))
    return np.array(out)
if __name__ == '__main__':
    arms = os.environ.get('ARMS', 'ADD,REPW,REPF').split(','); NB = int(os.environ.get('NB', 1000))
    for p in sys.argv[1:]:
        z = np.load(p).astype(np.float64).ravel(); assert len(z) == N, (p, len(z)); z = (z - z.mean()) / z.std()
        cw, cf = np.corrcoef(z, W)[0, 1], np.corrcoef(z, F)[0, 1]
        for a in arms:
            ref = {'REPW': P5, 'REPF': P5, 'REPWR': BASES['ADDR']}.get(a, BASES[a]); d, gs, st = gate(z, BASES[a], ref); sel = d[:2].mean(); conf = d[2:]
            bs = boot(st, ref, NB) if (conf > 0).all() else np.array([0.0])
            ok = (conf > 0).all() and (bs > 0).mean() >= 0.85
            print(f'{os.path.basename(p):40s} {a:5s} all {d.mean():+.7f} [{" ".join(f"{x*1e6:.0f}" for x in d)}]e-6 g {[float(x) for x in gs]} | sel{{0,1}} {sel:+.7f} conf{{2,3}} {conf.mean():+.7f} P {(bs > 0).mean():.3f}{"  PASS" if ok else ""} | corr W6b {cw:.3f} f24 {cf:.3f}', flush=True)
