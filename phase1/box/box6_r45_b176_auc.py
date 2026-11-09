#!/usr/bin/env python3
"""box6 R136: B176-component AUCs of the R45 joint-posterior taste on the v6q twin / real val.
Variants: point Rocchio (VINIT), PP posterior mean (mU.mV), PP predictive mean over samples, PP log-mean-exp,
PP within-slate softmax share; components gA5 (5-col composite, row AUC), t_b14_max (event AUC), pt3s2, s2pt, bu03.
Twin mode: events = first event per user in [C4, C4+DAY) (same as box6_b176_oracle8).
Real mode: rows = pool va_rowidx (B176 val rows); data < C4 only.
usage: D=box/work/twin6q SAMPLES=... [REAL=1] python box/box6_r45_b176_auc.py
"""
import os, sys
import numpy as np
sys.path.insert(0, 'box')
from mg_c4_twin3_common import C4, DAY, NU, NI, unit, user_sum, first_events

def auc(sc, yy):
    o = np.argsort(sc); yy = yy[o].astype(float); n1 = yy.sum(); n0 = len(yy) - n1
    if n1 == 0 or n0 == 0: return float('nan')
    r = np.arange(1, len(yy) + 1); return float((r[yy == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))
def std(v): return (v - v.mean()) / (v.std() + 1e-12)

REAL = int(os.environ.get('REAL', 0)); D = os.environ.get('D', 'data'); S = os.environ.get('SAMPLES', '')
VINIT = os.environ.get('VINIT', '')
T = np.load(f'{D}/train.npz'); o = np.argsort(T['r_ev'], kind='stable')
C = T['r_item'][o].reshape(-1, 10).astype(np.int64); y = T['r_click'][o].reshape(-1, 10).astype(bool)
eu = T['e_user'].astype(np.int64); ets = T['e_ts'].astype(np.int64); hoff = T['h_off']; hitem = T['h_item'].astype(np.int64); hts = T['h_ts'].astype(np.int64)
pre = ets < C4
pc = np.flatnonzero(y[pre].ravel()); pcu = np.repeat(eu[pre], 10)[pc]; pci = C[pre].ravel()[pc]; pct = np.repeat(ets[pre], 10)[pc]
hu = np.repeat(eu, np.diff(hoff)); mk = hts < C4; cu = np.r_[pcu, hu[mk]]; ci = np.r_[pci, hitem[mk]]
key = np.unique(cu * NI + ci)
if REAL:
    Z = np.load('adx/pool_rg/pool_r6_rg.npz'); vri = Z['va_rowidx']
    ev = T['r_ev'][vri]; rows = np.arange(len(vri))
    vu = np.repeat(eu[ev], 10); vi = C[ev].ravel(); vy = y[ev].ravel().astype(int)
    ein = np.repeat(np.arange(len(ev)), 10); cnt = np.bincount(ein); event_has = y[ev].any(1).astype(float)
    h_len = np.repeat(np.diff(hoff)[ev], 10)
    n_ev = np.bincount(eu[pre], minlength=NU); hc = np.bincount(eu[pre], weights=y[pre].any(1), minlength=NU); rate = (hc + 5 * hc.mean()) / (n_ev + 5)
    u_lev = np.log1p(n_ev)[vu]; u_hc = rate[vu]
else:
    VE = first_events(eu, ets, C4, C4 + DAY); vu = np.repeat(eu[VE], 10); vi = C[VE].ravel(); vy = y[VE].ravel().astype(int)
    ein = np.repeat(np.arange(len(VE)), 10); cnt = np.bincount(ein); event_has = y[VE].any(1).astype(float)
    h_len = np.repeat(np.diff(hoff)[VE], 10)
    n_ev = np.bincount(eu[pre], minlength=NU); hc = np.bincount(eu[pre], weights=y[pre].any(1), minlength=NU); rate = (hc + 5 * hc.mean()) / (n_ev + 5)
    u_lev = np.log1p(n_ev)[vu]; u_hc = rate[vu]
iclk = np.bincount(pci, minlength=NI); ilast = np.full(NI, -1, np.int64); np.maximum.at(ilast, pci, pct)
h = np.log1p(np.maximum((C4 - ilast[vi]) / 3600.0, 0)); i_clk = np.log1p(iclk)[vi]
wi = lambda v: v - (np.bincount(ein, weights=v) / cnt)[ein]
em = lambda v: np.bincount(ein, weights=v) / cnt
gA = {'taste_r25_x_i_lclk_W': .025, 'taste_r25_x_u_lev_W': .0175, 'i_lastclk_x_i_lastclk_E': -.015,
      'taste_r25_x_u_hc_E': -.015, 'taste_b14_x_h_len_W': .005}
pop = np.bincount(C[pre].ravel(), minlength=NI)[vi].astype(float)

def components(t):
    terms = {'taste_r25_x_i_lclk_W': wi(t * i_clk), 'taste_r25_x_u_lev_W': wi(t * u_lev),
             'i_lastclk_x_i_lastclk_E': h, 'taste_r25_x_u_hc_E': t * u_hc, 'taste_b14_x_h_len_W': wi(t * h_len)}
    act = np.log1p(np.bincount(key // NI, minlength=NU))[vu]; act = act - act.mean()
    return dict(gA5=auc(sum(g * std(terms[k]) for k, g in gA.items()), vy),
                tb14max=auc(em(t), event_has),
                pt3s2=auc(std(pop ** 3 * t ** 2), vy), s2pt=auc(std(pop * t), vy),
                bu03=auc(std(rate[vu] * t), vy), ixnact=auc(wi(act * t), vy))

def show(name, t, extra=None):
    d = components(t); d.update(extra or {})
    print(name + '\t' + '\t'.join(f'{k}={d[k]:.4f}' for k in ('gA5', 'tb14max', 'pt3s2', 's2pt', 'bu03', 'ixnact')) + (('\t' + extra['note']) if extra else ''))

# truth taste (twin only), same corrected construction
if os.environ.get('TRUTH'):
    tr = np.load(os.environ['TRUTH'], allow_pickle=True)
    Ut = unit(tr['U'].astype(np.float64)); Vt = unit(tr['V'].astype(np.float64))
    show('TRUE', np.einsum('nd,nd->n', Ut[vu], Vt[vi]))
# point Rocchio with VINIT (the pipeline baseline)
if VINIT:
    V0 = unit(np.load(VINIT).astype(np.float64)); U0 = unit(user_sum(key // NI, key % NI, V0))
    bad = np.linalg.norm(U0, axis=1) < .5; U0[bad] = unit(np.random.default_rng(5).standard_normal((bad.sum(), 8)))
    show('POINT', np.einsum('nd,nd->n', U0[vu], V0[vi]))
if S and os.path.exists(S):
    z = np.load(S); mU = unit(z['mU'].astype(np.float64)); mV = unit(z['mV'].astype(np.float64))
    b = float(z['params'][0]); Us = z['U'].astype(np.float64); Vs = z['V'].astype(np.float64)
    show('PP_MEAN(mU.mV)', np.einsum('nd,nd->n', mU[vu], mV[vi]))
    E_ = np.zeros(len(vu)); lme = None; sh = np.zeros(len(vu))
    acc = np.zeros(len(vu)); acc2 = np.zeros(len(vu)); lmeacc = np.zeros(len(vu))
    for k in range(len(Us)):
        u = unit(Us[k]); v = unit(Vs[k]); t = np.einsum('nd,nd->n', u[vu], v[vi]); acc += t; acc2 += t * t
        e = np.exp(b * (t.reshape(-1, 10) - t.reshape(-1, 10).max(1, keepdims=True))); sh += (e / e.sum(1, keepdims=True)).ravel()
        lmeacc += np.log(np.exp(b * t - b * t.max()).mean()) if False else 0
    pred = acc / len(Us); sd = np.sqrt(np.maximum(acc2 / len(Us) - pred ** 2, 0))
    show('PP_PRED(mean_s)', pred)
    show('PP_SHARE', sh / len(Us))
    show('PP_SD', sd)
print('R45_B176_AUC_DONE')
