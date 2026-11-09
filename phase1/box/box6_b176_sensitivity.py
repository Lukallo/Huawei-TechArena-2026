#!/usr/bin/env python3
"""box6 R136: sensitivity of B176 components to taste-estimator quality (cos with truth), 8 v6q twins.
Curves: (a) ITEM side: V at cos a with truth, U recomputed as Rocchio(V_a) (the real pipeline);
(b) USER side: U synthesised at cos a with truth, V = Vhat. Components gA5 (row) / t_b14_max (event)."""
import os, sys, multiprocessing as mp
import numpy as np
sys.path.insert(0, 'box')
from mg_c4_twin3_common import C4, DAY, NU, NI, unit, user_sum, first_events
DS = ['box/work/twin6q'] + [f'box/work/twin6q_s{s}' for s in (7, 8, 9, 18, 19, 20, 21)]
AS = [.6, .7, .8, .833, .9, .95, 1.0]

def auc(sc, yy):
    o = np.argsort(sc); yy = yy[o].astype(float); n1 = yy.sum(); n0 = len(yy) - n1
    if n1 == 0 or n0 == 0: return float('nan')
    r = np.arange(1, len(yy) + 1); return float((r[yy == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))
def std(v): return (v - v.mean()) / (v.std() + 1e-12)
def at_cos(T, a, rng):
    Nz = rng.standard_normal(T.shape)
    Nz -= (Nz * T).sum(1, keepdims=True) * T
    Nz = unit(Nz)
    return unit(a * T + np.sqrt(max(1 - a * a, 0)) * Nz)

def one(D):
    T = np.load(f'{D}/train.npz'); tr = np.load(f'{D}/truth.npz', allow_pickle=True)
    o = np.argsort(T['r_ev'], kind='stable'); C = T['r_item'][o].reshape(-1, 10).astype(np.int64); y = T['r_click'][o].reshape(-1, 10).astype(bool)
    eu = T['e_user'].astype(np.int64); ets = T['e_ts'].astype(np.int64); hoff = T['h_off']; hitem = T['h_item'].astype(np.int64); hts = T['h_ts'].astype(np.int64)
    Vt = unit(tr['V'].astype(np.float64)); Vh = unit(tr['Vhat'].astype(np.float64)); Ut = unit(tr['U'].astype(np.float64))
    pre = ets < C4
    pc = np.flatnonzero(y[pre].ravel()); pcu = np.repeat(eu[pre], 10)[pc]; pci = C[pre].ravel()[pc]
    hu = np.repeat(eu, np.diff(hoff)); mk = hts < C4; cu = np.r_[pcu, hu[mk]]; ci = np.r_[pci, hitem[mk]]
    key = np.unique(cu * NI + ci); Lu, Li = key // NI, key % NI
    VE = first_events(eu, ets, C4, C4 + DAY); vu = np.repeat(eu[VE], 10); vi = C[VE].ravel(); vy = y[VE].ravel().astype(int)
    event_has = y[VE].any(1).astype(float)
    ein = np.repeat(np.arange(len(VE)), 10); cnt = np.bincount(ein)
    wi = lambda v: v - (np.bincount(ein, weights=v) / cnt)[ein]
    em = lambda v: np.bincount(ein, weights=v) / cnt
    h_len = np.repeat(np.diff(hoff)[VE], 10)
    iclk = np.bincount(pci, minlength=NI); ilast = np.full(NI, -1, np.int64); np.maximum.at(ilast, pci, np.repeat(ets[pre], 10)[pc])
    h = np.log1p(np.maximum((C4 - ilast[vi]) / 3600.0, 0))
    n_ev = np.bincount(eu[pre], minlength=NU); hc = np.bincount(eu[pre], weights=y[pre].any(1), minlength=NU); rate = (hc + 5 * hc.mean()) / (n_ev + 5)
    u_lev = np.log1p(n_ev)[vu]; u_hc = rate[vu]; i_clk = np.log1p(iclk)[vi]
    gA = {'taste_r25_x_i_lclk_W': .025, 'taste_r25_x_u_lev_W': .0175, 'i_lastclk_x_i_lastclk_E': -.015,
          'taste_r25_x_u_hc_E': -.015, 'taste_b14_x_h_len_W': .005}
    def comp(t):
        terms = {'taste_r25_x_i_lclk_W': wi(t * h), 'taste_r25_x_u_lev_W': wi(t * u_lev),
                 'i_lastclk_x_i_lastclk_E': h, 'taste_r25_x_u_hc_E': t * u_hc, 'taste_b14_x_h_len_W': wi(t * h_len)}
        return auc(sum(g * std(terms[k]) for k, g in gA.items()), vy), auc(em(t), event_has)
    rng = np.random.default_rng(17)
    out = {}
    # (a) item side: V_a, U recomputed as Rocchio with V_a
    for a in AS:
        Va = Vh if a == .833 else at_cos(Vt, a, rng)
        Ua = unit(user_sum(Lu, Li, Va)); bad = np.linalg.norm(Ua, axis=1) < .5
        Ua[bad] = unit(np.random.default_rng(5).standard_normal((bad.sum(), 8)))
        out[f'item_{a}'] = comp(np.einsum('nd,nd->n', Ua[vu], Va[vi]))
    # (b) user side: U_a at cos a, V = Vhat
    for a in AS:
        Ua = Ut if a == 1.0 else at_cos(Ut, a, rng)
        out[f'user_{a}'] = comp(np.einsum('nd,nd->n', Ua[vu], Vh[vi]))
    return out

if __name__ == '__main__':
    with mp.get_context('fork').Pool(8) as P: res = P.map(one, DS)
    print('curve\ta\tgA5\ttb14max')
    for side in ('item', 'user'):
        for a in AS:
            g = np.nanmean([r[f'{side}_{a}'][0] for r in res]); t = np.nanmean([r[f'{side}_{a}'][1] for r in res])
            print(f'{side}\t{a}\t{g:.4f}\t{t:.4f}')
    print('SENS_DONE')
