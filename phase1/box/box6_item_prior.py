#!/usr/bin/env python3
"""box6: twin-learned item-vector prior (wolf R178 follow-up; our cold read says item precision is the lever).
Per calibrated v6q twin: bucket items by pre-cut click count {0,1,2,3-5,6-10,11-20,21+}; fit a ridge map
Vtrue ~ [Vhat, 1] on HALF the items (by item-hash split), apply out-of-fold to the other half -> Vadj; rebuild
the Rocchio user vector and score val rows; within-event pos-anchored AUC by activity group vs Vhat and true V.
usage: TWIN=box/work/twin6q OUT=box/work/item_prior/twin6q.json python box/box6_item_prior.py
"""
import os, sys, json
import numpy as np
from scipy.stats import rankdata
sys.path.insert(0, 'box')
from mg_c4_twin3_common import C4, DAY, NU, NI, unit, user_sum, first_events

def wau(score, y2d, grp):
    s2 = score.reshape(-1, 10); rk = rankdata(s2, axis=1)
    c_ = y2d.sum(1).astype(np.float64); n_ = 10.0 - c_
    num = (rk * y2d).sum(1) - c_ * (c_ + 1) / 2.0; den = c_ * n_
    mm = (c_ > 0) & (n_ > 0); out = {}
    for g_ in range(4):
        sel = mm & (grp == g_); out[g_] = float(num[sel].sum() / den[sel].sum())
    for key, gs in (("g02", (0, 1)), ("g05", (0, 1, 2))):
        sel = mm & np.isin(grp, gs); out[key] = float(num[sel].sum() / den[sel].sum())
    return out

def one(D):
    T = np.load(f'{D}/train.npz'); tr = np.load(f'{D}/truth.npz', allow_pickle=True)
    o = np.argsort(T['r_ev'], kind='stable'); C = T['r_item'][o].reshape(-1, 10).astype(np.int64); y = T['r_click'][o].reshape(-1, 10).astype(bool)
    eu = T['e_user'].astype(np.int64); ets = T['e_ts'].astype(np.int64); hoff = T['h_off']; hitem = T['h_item'].astype(np.int64); hts = T['h_ts'].astype(np.int64)
    Vt = unit(tr['V'].astype(np.float64)); Vh = unit(tr['Vhat'].astype(np.float64))
    pre = ets < C4
    pc = np.flatnonzero(y[pre].ravel()); pcu = np.repeat(eu[pre], 10)[pc]; pci = C[pre].ravel()[pc]
    nclk = np.bincount(pci, minlength=NI); nimp = np.bincount(C[pre].ravel(), minlength=NI)
    # item split by hash (independent of counts), fit on A, predict B, and vice versa
    ih = (np.arange(NI) * 2654435761 % (2 ** 32)) >> 31
    buckets = [(0, 0), (1, 1), (2, 2), (3, 5), (6, 10), (11, 20), (21, 10 ** 9)]
    Vadj = np.zeros_like(Vh)
    for lo, hi in buckets:
        m = (nclk >= lo) & (nclk <= hi)
        if m.sum() == 0: continue
        for side in (0, 1):
            fit = m & (ih == side); app = m & (ih == 1 - side)
            if fit.sum() < 20 or app.sum() == 0:
                Vadj[app] = Vh[app]; continue
            X = np.column_stack([Vh[fit], np.ones(fit.sum())]); Y = Vt[fit]
            W = np.linalg.solve(X.T @ X + 1e-6 * np.eye(9), X.T @ Y)
            Vadj[app] = np.column_stack([Vh[app], np.ones(app.sum())]) @ W
    Vadj = unit(Vadj)
    # user vectors: same Rocchio evidence as the cold-ceiling read
    hu = np.repeat(eu, np.diff(hoff)); mk = hts < C4
    cu = np.r_[pcu, hu[mk]]; ci = np.r_[pci, hitem[mk]]
    key = np.unique(cu * NI + ci)
    def roc(V):
        U = unit(user_sum(key // NI, key % NI, V)); bad = np.linalg.norm(U, axis=1) < .5
        U[bad] = unit(np.random.default_rng(5).standard_normal((bad.sum(), 8))); return U
    Ue = roc(Vh); Ua = roc(Vadj)
    VE = first_events(eu, ets, C4, C4 + DAY); vu = np.repeat(eu[VE], 10); vi = C[VE].ravel(); y2d = y[VE]
    npre = np.bincount(eu[pre], minlength=NU); grp = np.digitize(npre[eu[VE]], [1, 3, 6])
    out = {}
    for nm, U_, V_ in (('hat', Ue, Vh), ('adj', Ua, Vadj), ('hatU_trueV', Ue, Vt)):
        sc = np.einsum('nd,nd->n', U_[vu], V_[vi])
        r = wau(sc, y2d, grp); out[nm] = r
    # cos diagnostics by count bucket
    cosh = np.array([np.mean((Vh[m] * Vt[m]).sum(1)) if m.any() else np.nan for m in
                     [((nclk >= lo) & (nclk <= hi)) for lo, hi in buckets]])
    cosa = np.array([np.mean((Vadj[m] * Vt[m]).sum(1)) if m.any() else np.nan for m in
                     [((nclk >= lo) & (nclk <= hi)) for lo, hi in buckets]])
    return out, dict(cos_hat=cosh.tolist(), cos_adj=cosa.tolist(), n=[int(((nclk >= lo) & (nclk <= hi)).sum()) for lo, hi in buckets])

if __name__ == '__main__':
    D = os.environ['TWIN']; OUT = os.environ['OUT']
    out, diag = one(D)
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    json.dump(dict(twin=D, auc=out, diag=diag), open(OUT, 'w'), indent=1)
    print('RESULT', json.dumps(out), flush=True); print('DIAG', json.dumps(diag), flush=True)
    print('ITEM_PRIOR_DONE')
