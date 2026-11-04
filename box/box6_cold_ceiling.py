#!/usr/bin/env python3
"""box6: cold-user ceiling diagnostic (Marla 17:18). On the calibrated v6q twins:
per pre-cut activity group (0 / 1-2 / 3-5 / 6+ events), WITHIN-EVENT pos-anchored AUC of
  (a) pure taste with TRUE u,v:  cos(Ut,Vt)
  (b) pure taste with the pipeline-style ESTIMATE: cos(Ue,Vhat)  (Rocchio over pre-cut clicks)
  (c) the R136 gA5 tiny model with TU_TV vs EU_EV (the oracle component read)
  (d) pt3s2 (pop^3 * taste^2) true vs est.
Question: is the true-vector ceiling for 0-2-event users only a few points above the estimated /
P5 level (irreducible noise floor) or +0.05 (cold lane has real headroom)?
"""
import os, sys, json, multiprocessing as mp
import numpy as np
from scipy.stats import rankdata
sys.path.insert(0, 'box')
from mg_c4_twin3_common import C4, DAY, NU, NI, unit, user_sum, rep_flags, first_events

DS = ['box/work/twin6q'] + [f'box/work/twin6q_s{s}' for s in (7, 8, 9, 18, 19, 20, 21)]


def wau(score, y2d, grp):
    """within-event pos-anchored AUC by group; grp is per-event int (0..3).
    returns g -> (auc, nevents, nclicks, num, den) plus pooled 0-2 and 0-5 rows under keys 'g02','g05'."""
    sc = score.reshape(-1, 10)
    rk = rankdata(sc, axis=1)
    c = y2d.sum(1).astype(np.float64)
    n = 10.0 - c
    num = (rk * y2d).sum(1) - c * (c + 1) / 2.0
    den = c * n
    m = (c > 0) & (n > 0)
    out = {}
    for g in range(4):
        mm = m & (grp == g)
        N = float(num[mm].sum()); D = float(den[mm].sum())
        out[g] = (N / D if D > 0 else float('nan'), int(mm.sum()), int(c[mm].sum()), N, D)
    for key, gs in (('g02', (0, 1)), ('g05', (0, 1, 2))):
        mm = m & np.isin(grp, gs)
        N = float(num[mm].sum()); D = float(den[mm].sum())
        out[key] = (N / D if D > 0 else float('nan'), int(mm.sum()), int(c[mm].sum()), N, D)
    return out


def one(D):
    T = np.load(f'{D}/train.npz'); Z = np.load(f'{D}/twin.npz'); tr = np.load(f'{D}/truth.npz', allow_pickle=True)
    o = np.argsort(T['r_ev'], kind='stable')
    C = T['r_item'][o].reshape(-1, 10).astype(np.int64)
    y = T['r_click'][o].reshape(-1, 10).astype(bool)
    eu = T['e_user'].astype(np.int64); ets = T['e_ts'].astype(np.int64)
    hoff = T['h_off']; hitem = T['h_item'].astype(np.int64); hts = T['h_ts'].astype(np.int64)
    p = Z['p'].astype(np.float64)
    Vt = unit(tr['V'].astype(np.float64)); Vh = unit(tr['Vhat'].astype(np.float64)); Ut = unit(tr['U'].astype(np.float64))
    pre = ets < C4
    # pipeline-style estimated U: Rocchio over pre-cut clicks + in-window history clicks, Vhat
    pc = np.flatnonzero(y[pre].ravel()); pcu = np.repeat(eu[pre], 10)[pc]; pci = C[pre].ravel()[pc]
    hu = np.repeat(eu, np.diff(hoff)); mk = hts < C4
    cu = np.r_[pcu, hu[mk]]; ci = np.r_[pci, hitem[mk]]
    key = np.unique(cu * NI + ci); Ue = unit(user_sum(key // NI, key % NI, Vh))
    bad = np.linalg.norm(Ue, axis=1) < .5
    Ue[bad] = unit(np.random.default_rng(5).standard_normal((bad.sum(), 8)))
    # val events (first event per user in [C4, C4+DAY)) and per-event activity group
    VE = first_events(eu, ets, C4, C4 + DAY)
    vu = np.repeat(eu[VE], 10); vi = C[VE].ravel(); vy = y[VE].ravel().astype(np.float64)
    y2d = y[VE]
    npre = np.bincount(eu[pre], minlength=NU)
    grp = np.digitize(npre[eu[VE]], [1, 3, 6])  # 0:0, 1:1-2, 2:3-5, 3:6+
    # observed item counts/popularity from pre-cut rows
    ii = np.bincount(C[pre].ravel(), minlength=NI)
    pop = ii[vi].astype(np.float64)
    taste_t = np.einsum('nd,nd->n', Ut[vu], Vt[vi])
    taste_e = np.einsum('nd,nd->n', Ue[vu], Vh[vi])
    taste_te = np.einsum('nd,nd->n', Ut[vu], Vh[vi])
    taste_et = np.einsum('nd,nd->n', Ue[vu], Vt[vi])
    h_len = np.repeat(np.diff(hoff)[VE], 10)
    i_clk = np.log1p(ii)[vi]
    n_ev = np.bincount(eu[pre], minlength=NU); hc = np.bincount(eu[pre], weights=y[pre].any(1), minlength=NU)
    rate = (hc + 5 * hc.mean()) / (n_ev + 5)
    u_lev = np.log1p(n_ev)[vu]; u_hc = rate[vu]
    iclk_t = np.bincount(pci, minlength=NI)
    ilast = np.full(NI, -1, np.int64); np.maximum.at(ilast, pci, np.repeat(ets[pre], 10)[pc])
    h = np.log1p(np.maximum((C4 - ilast[vi]) / 3600.0, 0))
    ein = np.repeat(np.arange(len(VE)), 10); cnt = np.bincount(ein)
    wi = lambda v: v - (np.bincount(ein, weights=v) / cnt)[ein]
    em = lambda v: np.bincount(ein, weights=v) / cnt
    std = lambda v: (v - v.mean()) / (v.std() + 1e-12)
    gA = {'taste_r25_x_i_lclk_W': .025, 'taste_r25_x_u_lev_W': .0175, 'i_lastclk_x_i_lastclk_E': -.015,
          'taste_r25_x_u_hc_E': -.015, 'taste_b14_x_h_len_W': .005}

    def gA_score(t):
        terms = {'taste_r25_x_i_lclk_W': wi(t * i_clk), 'taste_r25_x_u_lev_W': wi(t * u_lev),
                 'i_lastclk_x_i_lastclk_E': h, 'taste_r25_x_u_hc_E': t * u_hc,
                 'taste_b14_x_h_len_W': wi(t * h_len)}
        return sum(g * std(terms[k]) for k, g in gA.items())

    sc = {'taste_TU_TV': taste_t, 'taste_EU_EV': taste_e, 'taste_TU_EV': taste_te, 'taste_EU_TV': taste_et,
          'gA5_TU_TV': gA_score(taste_t), 'gA5_EU_EV': gA_score(taste_e),
          'pt3s2_TU_TV': std(pop ** 3 * taste_t ** 2), 'pt3s2_EU_EV': std(pop ** 3 * taste_e ** 2)}
    out = {}
    meta = {}
    for k, s in sc.items():
        r = wau(s, y2d, grp)
        out[k] = {g: r[g][0] for g in (0, 1, 2, 3, 'g02', 'g05')}
        if k == 'taste_TU_TV':
            meta = {str(g): [r[g][1], r[g][2]] for g in (0, 1, 2, 3, 'g02', 'g05')}
    return out, meta, len(VE)


if __name__ == '__main__':
    with mp.get_context('fork').Pool(8) as P:
        res = P.map(one, DS)
    keys = list(res[0][0])
    print('n_twins', len(res), 'mean_val_events %.0f' % np.mean([r[2] for r in res]))
    print('groups: 0 / 1-2 / 3-5 / 6+ pre-cut events; cells = within-event pos-anchored AUC (mean over twins)')
    print('score\tg0\tg1_2\tg3_5\tg6p\tg02_pooled\tg05_pooled')
    for k in keys:
        v = np.array([[r[0][k][g] for g in (0, 1, 2, 3, 'g02', 'g05')] for r in res], np.float64)
        m = np.nanmean(v, axis=0)
        print('%s\t%.4f\t%.4f\t%.4f\t%.4f\t%.4f\t%.4f' % (k, m[0], m[1], m[2], m[3], m[4], m[5]))
    print('event/clik counts per group (first twin):', res[0][1])
    print('per-twin taste_TU_TV g0..g3:')
    for i, r in enumerate(res):
        print(i, ' '.join('%.4f' % r[0]['taste_TU_TV'][g] for g in range(4)))
    print('COLD_CEILING_DONE')
