import os, sys, numpy as np
sys.argv = ['x']; sys.path.insert(0, '/home/user/work/jules'); import jgate as J
L = lambda n: np.load(n).astype(np.float64).ravel(); z = lambda v: (v - v.mean()) / v.std(); I = '/home/user/work/in'
parts = ['taste_r25_x_i_lclk_W', 'taste_r25_x_u_lev_W', 'i_lastclk_x_i_lastclk_E', 'taste_r25_x_u_hc_E', 'taste_b14_x_h_len_W']; g = [0.025, 0.0175, -0.015, -0.015, 0.005]
Pv = {p: L(f'box1c_gA_{p}_va.npy') for p in parts}; Pe = {p: L(f'box1c_gA_{p}_ev.npy') for p in parts}
comp = lambda P, q: sum(gi * P[p] for gi, p in zip(g, parts) if p != 'i_lastclk_x_i_lastclk_E') + (-0.015 * q if q is not None else 0)
G5 = L('box1c_gA5comp_va.npy')
CAND = J.P5 - 0.07 * J.F + 0.07 * z(L('magpie_f24jb015bu03_va.npy')) + 0.0375 * z(G5) + 0.0125 * z(L(f'{I}/box2_gE_tb14max_va.npy')) \
       + 0.0125 * z(L('box1c_gA_i_limp_x_i_ctr_W_va.npy')) + 0.0175 * z(L('box1c_anti10_add_va.npy')) - 0.0125 * z(L('/home/user/work/jout/jules_cdm_va.npy'))
from sklearn.metrics import roc_auc_score as A
print('candidate in-sample vs P5:', round(A(J.y, CAND) - A(J.y, J.P5), 7), flush=True)
BASE = CAND - 0.0375 * z(G5)
J.GR = np.round(np.arange(0, 0.0751, 0.0025), 4)
qv, qe = Pv['i_lastclk_x_i_lastclk_E'], Pe['i_lastclk_x_i_lastclk_E']
print('i_lastclk2 E: va p50/p95/p99/max', np.percentile(qv, [50, 95, 99]).round(3), qv.max().round(3), '| ev', np.percentile(qe, [50, 95, 99]).round(3), qe.max().round(3))
print('val-sd units: ev mean', qe.mean().round(3), '(both sides std per side; caps applied in value space to both)')
V = {'orig': (qv, qe)}
for pc in (95, 99):
    lo, hi = np.percentile(qv, [100 - pc, pc]); V[f'cap{pc}'] = (np.clip(qv, lo, hi), np.clip(qe, lo, hi))
    print(f'cap p{pc}: [{lo:.3f}, {hi:.3f}] touches va {np.mean((qv < lo) | (qv > hi)):.4f}, ev {np.mean((qe < lo) | (qe > hi)):.4f} ({int(((qe < lo) | (qe > hi)).sum())} eval rows)')
V['removed'] = (None, None)
for nm, (a, b_) in (V.items() if os.environ.get("SKIP") is None else []):
    zc = z(comp(Pv, a)); d, gs, st = J.gate(zc, BASE, CAND); bs = J.boot(st, CAND, 1000)
    print(f'{nm:8s} SWAP for gA5c vs candidate: all {d.mean():+.7f} [{" ".join(f"{x*1e6:.1f}" for x in d)}]e-6 g {[float(x) for x in gs]} sel {d[:2].mean():+.7f} conf {d[2:].mean():+.7f} P(>cand) {(bs > 0).mean():.3f} | corr w/ gA5c {np.corrcoef(zc, G5)[0, 1]:.5f}', flush=True)
    if b_ is not None or nm == 'removed':
        ce = comp(Pe, b_); np.save(f'g5c_{nm}_va.npy', zc.astype(np.float32)); np.save(f'g5c_{nm}_ev.npy', ((ce - ce.mean()) / ce.std()).astype(np.float32))
print('--- fixed g 0.0375 (no refit), delta vs candidate per house half, + stitched-all bootstrap')
for nm in ('cap95', 'cap99', 'removed'):
    zc = np.load(f'g5c_{nm}_va.npy').astype(np.float64); s = BASE + 0.0375 * zc
    d = [A(J.y[~tr], s[~tr]) - A(J.y[~tr], CAND[~tr]) for tr in J.S]; bs = J.boot(s, CAND, 1000)
    print(f'{nm:8s} fixed: all {np.mean(d):+.7f} [{" ".join(f"{x*1e6:.1f}" for x in d)}]e-6 | full-val {A(J.y, s) - A(J.y, CAND):+.7f} | P(cap >= cand) {(bs >= 0).mean():.3f}, p10 {np.percentile(bs, 10):+.7f}')
