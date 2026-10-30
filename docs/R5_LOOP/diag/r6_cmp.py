# Discoverer round 6, steps 2-4: twin v3 calibration table, real-vs-twin gaps of one light estimator, ceilings.
# Light estimator (identical code on both worlds, VAL_DAY=4 first events, cross-fitted by user halves): 11-way MNL,
#   candidate utility on [taste cos (Rocchio + skips, pre-C4), taste x log clicks, e.m_g, e.(f-m_g), log pi_hat(g),
#   rep, rep x recent, log item impressions]; outside on [user has-click logit, log events, log h_len].
#   Exposure basis: impressions strictly before C4 + the val slates (the Q11 rule), k-means K=20 on it.
#   Real taste vectors: ft k14 8-sphere (day 4). Twin: truth + noise at cos 0.833 (5b T3 ft-on-twin level).
# Twin metrics are expectations over R fresh label draws of the val events (one multinomial draw per slate).
import os, sys, json, numpy as np
from scipy.optimize import minimize
from sklearn.metrics import roc_auc_score as AUC
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from r6_common import *

R_DRAWS = int(os.environ.get('R_DRAWS', 8)); rng = np.random.default_rng(66)
guard('start')
Rl = load_real(); eu, ets = Rl['eu'], Rl['ets']; nE = len(eu)
REPr, RNKr = rep_flags(Rl['cand'], Rl['hoff'], Rl['hitem'])
TW = np.load('data/twin_v3/twin.npz'); TR = np.load('data/twin_v3/truth.npz'); PAR = json.loads(str(TR['params']))
lab_true = TR['lab']; G_true = TR['G']; mg_true = TR['mg']
log(f'twin params {PAR}')

# real click log (train + eval histories, deduplicated by (u, i, minute)), as r6_twin3.py
Ev = np.load('data/eval.npz')
hu = np.r_[eu[np.repeat(np.arange(nE), np.diff(Rl['hoff']))], Ev['e_user'].astype(np.int64)[np.repeat(np.arange(len(Ev['e_ts'])), np.diff(Ev['h_off']))]]
hi = np.r_[Rl['hitem'], Ev['h_item'].astype(np.int32)]; ht = np.r_[Rl['hts'], Ev['h_ts'].astype(np.int64)]
key = np.unique((hu * NI + hi) * 2**22 + (ht - ht.min()) // 60)
rcl_u = ((key // 2**22) // NI).astype(np.int64); rcl_i = ((key // 2**22) % NI).astype(np.int32); rcl_t = (key % 2**22) * 60 + ht.min()
del hu, hi, ht, key, Ev
Vf = np.load(f'data/ft_c{C4}_k14_r0.4_c0.35_e8.npz')['V']; Vc = Vf - Vf.mean(0)
V_real = unit(Vc @ np.linalg.svd(Vc, full_matrices=False)[2][:8].T).astype(F32); del Vf, Vc

worlds = {
    'real': dict(C=Rl['cand'], Y=Rl['Y'].astype(bool), rep=REPr, rnk=RNKr, hlen=np.diff(Rl['hoff']).clip(0, 20),
                 cl_u=rcl_u, cl_i=rcl_i, cl_t=rcl_t, V=V_real),
    'twin': dict(C=TW['C'], Y=TW['y'].astype(bool), rep=TW['rep'], rnk=TW['rnk'], hlen=TW['Lev'].astype(np.int64),
                 cl_u=TW['cl_u'].astype(np.int64), cl_i=TW['cl_i'], cl_t=TW['cl_t'], V=TR['Vhat'], p=TW['p']),
}
del Rl
vev = first_events(eu, ets, C4, T0 + 7 * DAY); U = eu[vev]; nV = len(vev)
half = (U * 2654435761 % 1000003) % 2 == 0
dl = (ets[vev] - C4) / 3600.0
log(f'val events {nV:,}')

# ================================================================== step 2: calibration statistics
cal = {}
def group_split(W):
    C, rep = W['C'], W['rep']; L = lab_true[C]; fr = ~rep
    out = {}
    for nm, A, B in (('odd/even', (np.arange(nE) % 2 == 0), (np.arange(nE) % 2 == 1)),
                     ('days0-3/4-6', ets < C4, ets >= C4)):
        def shares(m):
            mm = fr & m[:, None]; uu = np.repeat(eu, 10)[mm.ravel()]; gg = L[mm]
            c = np.bincount(uu * K + gg, minlength=NU * K).reshape(NU, K).astype(float); return c
        ca, cb = shares(A), shares(B); ok = (ca.sum(1) >= 30) & (cb.sum(1) >= 30)
        sa = ca[ok] / ca[ok].sum(1, keepdims=True); sb = cb[ok] / cb[ok].sum(1, keepdims=True)
        out[nm] = float(np.mean([np.corrcoef(sa[:, g], sb[:, g])[0, 1] for g in range(K)]))
    # P(two fresh slots share a group), distinct groups per slate (events with all 10 fresh)
    a10 = fr.all(1); Ls = np.sort(L[a10], 1)
    oh = np.zeros((a10.sum(), K)); np.add.at(oh, (np.repeat(np.arange(a10.sum()), 10), L[a10].ravel()), 1)
    out['P(same group|pair)'] = float(((oh * (oh - 1)).sum(1) / 90).mean()); out['distinct groups'] = float((oh > 0).sum(1).mean())
    return out
for wn, W in worlds.items():
    guard(f'cal {wn}')
    g = group_split(W); Y = W['Y']; has = Y.any(1)
    hl = W['hlen']
    g.update({'has-click': float(has.mean()), 'repeat slots': float(W['rep'].mean()), 'repeat CTR': float(Y[W['rep']].mean()),
              'fresh CTR': float(Y[~W['rep']].mean()),
              'has-click by h_len 0/1-4/5-19/20': [round(float(has[(hl >= a) & (hl <= b)].mean()), 4) for a, b in ((0, 0), (1, 4), (5, 19), (20, 20))]})
    cal[wn] = g
    log(f'  {wn}: {g}')

# ================================================================== features
def features(W):
    C, Y, rep, rnk = W['C'], W['Y'], W['rep'], W['rnk']; Vh = W['V']
    pe = np.flatnonzero(ets < C4)
    Iu = np.r_[np.repeat(eu[pe], 10), np.repeat(U, 10)]; Ii = np.r_[C[pe].ravel(), C[vev].ravel()]
    G4, lab4, ni4 = basis(Iu, Ii)
    m4 = group_means(G4, lab4, ni4.astype(float))
    E = unit(user_sum(Iu, Ii, G4)).astype(F32)
    g4 = np.maximum(lab4[Ii], 0); nug = np.bincount(Iu * K + g4, minlength=NU * K).reshape(NU, K).astype(float)
    pg = nug.sum(0) / nug.sum(); pih = (nug + 5 * pg) / (nug.sum(1, keepdims=True) + 5)
    del Iu, Ii
    pre = W['cl_t'] < C4; kk = np.unique(W['cl_u'][pre] * NI + W['cl_i'][pre]); cu, ci = kk // NI, kk % NI
    skm = ~Y[pe]; su = np.repeat(eu[pe], 10)[skm.ravel()]; si = C[pe][skm]
    nc = np.bincount(cu, minlength=NU)[:, None].astype(float); ns = np.bincount(su, minlength=NU)[:, None].astype(float)
    def roc(Vx):
        Qa = user_sum(cu, ci, Vx); Qb = user_sum(su, si, Vx)
        return unit(Qa / np.maximum(nc, 1) - 0.8 * (ns / (ns + 50)) * Qb / np.maximum(ns, 1)).astype(F32)
    Q = roc(Vh)
    nev = np.bincount(eu[pe], minlength=NU).astype(float); nhas = np.bincount(eu[pe], weights=Y[pe].any(1), minlength=NU)
    rate = (nhas + 5 * nhas.sum() / nev.sum()) / (nev + 5)
    Cv = C[vev]; Lg = np.maximum(lab4[Cv], 0)
    F = dict(
        taste=np.einsum('bd,bkd->bk', Q[U], Vh[Cv]),
        grp=np.einsum('bd,bkd->bk', E[U], m4[Lg]),
        win=np.einsum('bd,bkd->bk', E[U], G4[Cv]) - np.einsum('bd,bkd->bk', E[U], m4[Lg]),
        lpi=np.log(pih[U[:, None], Lg] / pg[Lg]),
        rep=rep[vev].astype(float), reprec=(rep[vev] & (rnk[vev] <= 3) & (rnk[vev] > 0)).astype(float),
        pop=np.log1p(ni4[Cv]).astype(float))
    F['tastexn'] = F['taste'] * np.log1p(nc[U])
    Z = np.c_[np.log(rate[U] / (1 - rate[U])), np.log1p(nev[U]), np.log1p(W['hlen'][vev])]
    aux = dict(nimp=np.bincount(np.repeat(eu[pe], 10), minlength=NU)[U], pop_i=ni4[Cv], roc=roc, cu=cu, ci=ci, su=su, si=si, nc=nc, ns=ns)
    return F, Z, aux

CAND = ['taste', 'tastexn', 'grp', 'win', 'lpi', 'rep', 'reprec', 'pop']
def stack(F, cols):
    X = np.stack([F[c] for c in cols], 2).astype(np.float64)
    mu = X.reshape(-1, X.shape[2]).mean(0); sd = X.reshape(-1, X.shape[2]).std(0) + 1e-9
    return (X - mu) / sd
def fit_mnl(X, Z, Y, sel):
    Xs, Zs, Ys = X[sel], np.c_[np.ones(sel.sum()), Z[sel]], Y[sel]; has = Ys.any(1); nb = X.shape[2]
    def f(w):
        z = Xs @ w[:nb]; zo = Zs @ w[nb:]; mx = np.maximum(z.max(1), zo)
        ez = np.exp(z - mx[:, None]); eo = np.exp(zo - mx); S = ez.sum(1) + eo
        p = ez / S[:, None]; po = eo / S
        ll = np.where(has, (z * Ys).sum(1), zo) - mx - np.log(S)
        gx = np.einsum('bk,bkd->d', Ys - p, Xs); go = Zs.T @ ((~has) - po)
        return -ll.sum(), -np.r_[gx, go]
    w0 = np.zeros(nb + Zs.shape[1]); w0[nb] = 2.5
    return minimize(f, w0, jac=True, method='L-BFGS-B').x
def pred_mnl(X, Z, w):
    nb = X.shape[2]; z = X @ w[:nb]; zo = np.c_[np.ones(len(Z)), Z] @ w[nb:]; mx = np.maximum(z.max(1), zo)
    ez = np.exp(z - mx[:, None]); return ez / (ez.sum(1) + np.exp(zo - mx))[:, None]
def crossfit(X, Z, Y):
    P = np.zeros(Y.shape)
    for h in (half, ~half):
        P[~h] = pred_mnl(X[~h], Z[~h], fit_mnl(X, Z, Y, h))
    return P

# ---- metrics
def ev_within(P, Y):
    """per-event within AUC (nan for events without a click)."""
    has = Y.any(1); out = np.full(len(P), np.nan); s = P[has]; sc = s[Y[has]][:, None]
    out[has] = (((s < sc).sum(1) + 0.5 * ((s == sc).sum(1) - 1)) / 9); return out
def ev_within_rows(P, Y, rowm):
    """within AUC of events whose click is in row-segment rowm."""
    has = Y.any(1) & (Y & rowm).any(1); out = np.full(len(P), np.nan); s = P[has]; sc = s[Y[has]][:, None]
    out[has] = (((s < sc).sum(1) + 0.5 * ((s == sc).sum(1) - 1)) / 9); return out
def wauc(s, y, w):
    o = np.argsort(s, kind='stable'); s, y, w = s[o], y[o], w[o]
    wn = w * (~y); wp = w * y; cn = np.cumsum(wn) - wn          # scores are continuous MNL probabilities: no ties
    return float((wp * cn).sum() / (wp.sum() * wn.sum()))

EVSEG = dict(
    h_len={'0': lambda A: A['hl'] == 0, '1-4': lambda A: (A['hl'] >= 1) & (A['hl'] <= 4), '5-19': lambda A: (A['hl'] >= 5) & (A['hl'] <= 19), '20': lambda A: A['hl'] == 20},
    n_imp={'0-49': lambda A: A['ni'] < 50, '50-199': lambda A: (A['ni'] >= 50) & (A['ni'] < 200), '200-599': lambda A: (A['ni'] >= 200) & (A['ni'] < 600), '600+': lambda A: A['ni'] >= 600},
    delay={'0-24h': lambda A: dl < 24, '24-48h': lambda A: (dl >= 24) & (dl < 48), '48h+': lambda A: dl >= 48})
def rowsegs(A):
    out = {'repeat': {'fresh': ~A['rep'], 'repeat': A['rep']}}
    q = np.quantile(np.log1p(A['pop']), [0.2, 0.4, 0.6, 0.8]); pq = np.searchsorted(q, np.log1p(A['pop']))
    out['item pop quintile'] = {f'q{j + 1}': pq == j for j in range(5)}
    out['item group (true)'] = {f'g{g}': A['grp'] == g for g in range(K)}
    return out

def all_metrics(P, Y, A, w=None):
    """global / within / has-click AUC overall and per segment; w = event weights (bootstrap)."""
    nV_ = len(P); w = np.ones(nV_) if w is None else w; wr = np.repeat(w, 10)
    has = Y.any(1); ewi = ev_within(P, Y); S = P.sum(1)
    res = {'all': (wauc(P.ravel(), Y.ravel(), wr), np.nansum(ewi * w) / w[has].sum(), wauc(S, has, w))}
    for sn, segs in EVSEG.items():
        for k, fn in segs.items():
            m = fn(A); mr = np.repeat(m, 10)
            res[f'{sn}:{k}'] = (wauc(P.ravel()[mr], Y.ravel()[mr], wr[mr]), np.nansum((ewi * w)[m & has]) / w[m & has].sum(), wauc(S[m], has[m], w[m]))
    for sn, segs in rowsegs(A).items():
        for k, rm in segs.items():
            e2 = ev_within_rows(P, Y, rm); ok = ~np.isnan(e2); rmf = rm.ravel()
            res[f'{sn}:{k}'] = (wauc(P.ravel()[rmf], Y.ravel()[rmf], wr[rmf]), np.nansum((e2 * w)[ok]) / w[ok].sum(), np.nan)
    return res

def draw_labels(Pt):
    cs = np.cumsum(Pt, 1); r = rng.random(len(Pt))[:, None]; k = (cs < r).sum(1)
    Y = np.zeros(Pt.shape, bool); hit = k < 10; Y[np.flatnonzero(hit), k[hit]] = True; return Y

# ================================================================== build features
FT = {}
for wn, W in worlds.items():
    guard(f'features {wn}')
    F, Z, aux = features(W)
    A = dict(hl=W['hlen'][vev], ni=aux['nimp'], rep=W['rep'][vev], pop=aux['pop_i'], grp=lab_true[W['C'][vev]])
    FT[wn] = (F, Z, aux, A)
    log(f'  {wn}: features built')

# CTR by exposure decile (fresh val rows; e.f on own basis), and the IIA coefficient (r5b_iia.py form)
def iia(F, Y, rep):
    from scipy.optimize import minimize_scalar
    s = F['taste']; has = Y.any(1)
    def nll(b):
        z = b * s[has] + 0.4 * rep[has]; return -((z * Y[has]).sum(1) - np.log(np.exp(z).sum(1))).mean()
    beta = minimize_scalar(nll, bounds=(0.1, 30), method='bounded').x; u = beta * s + 0.4 * rep
    lse = np.log(np.exp(u).sum(1, keepdims=True)); comp = np.log(np.maximum(np.exp(lse) - np.exp(u), 1e-300))
    own, cmp_, y, none = u.ravel(), comp.ravel(), Y.ravel(), np.repeat(~has, 10)
    sel = (y == 1) | none; X = np.c_[own[sel], cmp_[sel], np.ones(sel.sum())]; t = y[sel].astype(float); wv = np.zeros(3)
    for _ in range(30):
        p = 1 / (1 + np.exp(-X @ wv)); H = (X * (p * (1 - p))[:, None]).T @ X; wv += np.linalg.solve(H, X.T @ (t - p))
    return float(wv[1]), float(np.sqrt(np.diag(np.linalg.inv(H)))[1])
for wn in worlds:
    F, Z, aux, A = FT[wn]; W = worlds[wn]; Yv = W['Y'][vev]
    ef = F['grp'] + F['win']; fr = ~A['rep']; q = np.quantile(ef[fr], np.linspace(0.1, 0.9, 9)); d = np.searchsorted(q, ef)
    ctr_src = W['p'][vev] if 'p' in W else Yv
    cal[wn]['CTR by e.f decile (fresh val rows)'] = [round(float(ctr_src[fr & (d == j)].mean()), 4) for j in range(10)]
    cal[wn]['IIA competitor coef (se)'] = iia(F, Yv, W['rep'][vev].astype(float))
    cal[wn]['within AUC e.f / taste (fresh, clicked)'] = (round(within_auc(ef, Yv, fr), 4), round(within_auc(F['taste'], Yv, fr), 4))
    log(f"  {wn}: CTR by decile {cal[wn]['CTR by e.f decile (fresh val rows)']}; IIA {cal[wn]['IIA competitor coef (se)']}; within {cal[wn]['within AUC e.f / taste (fresh, clicked)']}")
json.dump(cal, open('docs/R5_LOOP/diag/r6_cal.json', 'w'), indent=1)

# ================================================================== step 3: estimator on real and twin
guard('estimator')
Xr = stack(FT['real'][0], CAND); Zr = FT['real'][1]; Yr = worlds['real']['Y'][vev]
Pr = crossfit(Xr, Zr, Yr); Ar = FT['real'][3]
M_real = all_metrics(Pr, Yr, Ar)
log(f"real estimator: global {M_real['all'][0]:.5f} within {M_real['all'][1]:.5f} has {M_real['all'][2]:.5f}")
# real bootstrap (Poisson event weights)
BS = []
for b in range(40):
    BS.append(all_metrics(Pr, Yr, Ar, rng.poisson(1.0, nV).astype(float)))
SE = {k: tuple(np.nanstd([bb[k][j] for bb in BS]) for j in range(3)) for k in M_real}
log('real bootstrap done')

Xt = stack(FT['twin'][0], CAND); Zt = FT['twin'][1]; At = FT['twin'][3]; Pt_true = worlds['twin']['p'][vev].astype(np.float64)
draws = [worlds['twin']['Y'][vev]] + [draw_labels(Pt_true) for _ in range(R_DRAWS - 1)]
def twin_eval(Xx, Zx, tag, with_conv=False):
    out = []; conv = []
    for Yd in draws:
        # the Rocchio/has-click features are pre-C4, label draws only touch the val events, so features stay fixed
        P = crossfit(Xx, Zx, Yd); m = all_metrics(P, Yd, At); out.append(m)
        if with_conv:
            # conversion of a segment's within / has-click gap into global AUC: swap in the true shares (or the true
            # P(any)) on that segment only and read dGlobal / dMetric
            S_hat = P.sum(1, keepdims=True); S_tru = Pt_true.sum(1, keepdims=True)
            sh_swap = S_hat * Pt_true / S_tru; any_swap = S_tru * P / S_hat
            cv = {}
            g0 = m['all'][0]
            for key_, mask, kind in seg_masks(At):
                Pm = P.copy()
                if kind == 'ev':
                    Pm[mask] = sh_swap[mask]; mm = all_metrics_one(Pm, Yd, mask, 'ev')
                    Pa = P.copy(); Pa[mask] = any_swap[mask]; ma = all_metrics_one(Pa, Yd, mask, 'ev')
                    gW = AUC(Yd.ravel(), Pm.ravel()) - g0; dW = mm[1] - m[key_][1]
                    gH = AUC(Yd.ravel(), Pa.ravel()) - g0; dH = ma[2] - m[key_][2]
                    cv[key_] = (gW / dW if abs(dW) > 1e-5 else np.nan, gH / dH if abs(dH) > 1e-5 else np.nan)
                else:
                    Pm[mask] = sh_swap[mask]; mm = all_metrics_one(Pm, Yd, mask, 'row')
                    gW = AUC(Yd.ravel(), Pm.ravel()) - g0; dW = mm[1] - m[key_][1]
                    cv[key_] = (gW / dW if abs(dW) > 1e-5 else np.nan, np.nan)
            conv.append(cv)
    mean = {k: tuple(np.nanmean([o[k][j] for o in out]) for j in range(3)) for k in out[0]}
    sd = {k: tuple(np.nanstd([o[k][j] for o in out]) / np.sqrt(len(out)) for j in range(3)) for k in out[0]}
    cvm = {k: tuple(np.nanmedian([c[k][j] for c in conv]) for j in range(2)) for k in conv[0]} if conv else None
    log(f"twin [{tag}]: global {mean['all'][0]:.5f} within {mean['all'][1]:.5f} has {mean['all'][2]:.5f}")
    return mean, sd, cvm
def seg_masks(A):
    out = [('all', np.ones(len(A['hl']), bool), 'ev')]
    for sn, segs in EVSEG.items():
        for k, fn in segs.items(): out.append((f'{sn}:{k}', fn(A), 'ev'))
    for sn, segs in rowsegs(A).items():
        for k, rm in segs.items(): out.append((f'{sn}:{k}', rm, 'row'))
    return out
def all_metrics_one(P, Y, mask, kind):
    if kind == 'ev':
        has = Y.any(1); ewi = ev_within(P, Y); m = mask
        return (np.nan, np.nanmean(ewi[m & has]), AUC(has[m], P.sum(1)[m]))
    e2 = ev_within_rows(P, Y, mask); return (np.nan, np.nanmean(e2), np.nan)

M_twin, SD_twin, CONV = twin_eval(Xt, Zt, 'estimator', with_conv=True)
oracle = []
for Yd in draws:
    oracle.append((AUC(Yd.ravel(), Pt_true.ravel()), np.nanmean(ev_within(Pt_true, Yd)), AUC(Yd.any(1), Pt_true.sum(1))))
oracle = tuple(np.mean(oracle, 0)); log(f'twin oracle (true p): global {oracle[0]:.5f} within {oracle[1]:.5f} has {oracle[2]:.5f}')

gaps = []
for k in M_real:
    gr, wr_, hr = M_real[k]; gt, wt, htw = M_twin[k]; cW, cH = CONV.get(k, (np.nan, np.nan))
    val = (wr_ - wt) * cW + ((hr - htw) * cH if not np.isnan(hr) and not np.isnan(cH) else 0.0)
    se_v = np.sqrt((SE[k][1] * (cW if not np.isnan(cW) else 0)) ** 2 + ((SE[k][2] * cH) ** 2 if not np.isnan(cH) and not np.isnan(SE[k][2]) else 0))
    gaps.append(dict(seg=k, real=(gr, wr_, hr), twin=(gt, wt, htw), se_real=SE[k], conv=(cW, cH), value=val, value_se=se_v))
json.dump(dict(M_real=M_real, M_twin=M_twin, SE=SE, SD_twin=SD_twin, CONV=CONV, oracle=oracle, gaps=gaps),
          open('docs/R5_LOOP/diag/r6_gaps.json', 'w'), indent=1, default=lambda x: float(x) if np.isscalar(x) else str(x))
print('\nsegment | real global/within/has (se) | twin global/within/has | dWithin | dHas | conv W,H | value in global AUC (se)')
for g in gaps:
    r, t = g['real'], g['twin']
    print(f"{g['seg']:24s} | {r[0]:.4f} {r[1]:.4f} {r[2]:.4f} ({g['se_real'][1]:.4f},{g['se_real'][2]:.4f}) | {t[0]:.4f} {t[1]:.4f} {t[2]:.4f} | "
          f"{r[1] - t[1]:+.4f} | {r[2] - t[2]:+.4f} | {g['conv'][0]:.3f},{g['conv'][1]:.3f} | {g['value']:+.5f} ({g['value_se']:.5f})", flush=True)

# ================================================================== step 4: ceilings on the twin (feature swaps)
guard('ceilings')
F, Z, aux, A = FT['twin']; V_true = TR['V']; U_true = TR['U']; E_true = TR['E']; LPI = TR['LPI']
Cv = worlds['twin']['C'][vev]; lt = lab_true[Cv]
def with_(**kw):
    F2 = dict(F); F2.update(kw); F2['tastexn'] = F2['taste'] * np.log1p(aux['nc'][U]); return F2
def roc_cos(Vx): Q = aux['roc'](Vx); return np.einsum('bd,bkd->bk', Q[U], Vx[Cv])
def noisyV(c_target, seed=5):
    r = np.random.default_rng(seed); Nz = r.standard_normal(V_true.shape).astype(F32); lo, hi = 0.0, 3.0
    for _ in range(30):
        s = (lo + hi) / 2; c = (unit(V_true + s * Nz / np.sqrt(8)) * V_true).sum(1).mean(); lo, hi = (s, hi) if c > c_target else (lo, s)
    return unit(V_true + s * Nz / np.sqrt(8)).astype(F32)
true_expo = dict(grp=np.einsum('bd,bkd->bk', E_true[U], mg_true[lt]), win=np.einsum('bd,bkd->bk', E_true[U], G_true[Cv] - mg_true[lt]), lpi=LPI[U[:, None], lt].astype(float))
ZT = np.c_[Z, TR['ZU'][U]]
arms = {}
draws = draws[:max(4, R_DRAWS // 2)]
arms['estimator'] = twin_eval(Xt, Zt, 'estimator')[0]['all']
for c_ in (0.80, 0.833, 0.843, 0.853, 0.87, 0.90, 0.95):
    arms[f'V cos {c_}'] = twin_eval(stack(with_(taste=roc_cos(noisyV(c_))), CAND), Zt, f'V cos {c_}')[0]['all']
arms['V true (Rocchio)'] = twin_eval(stack(with_(taste=roc_cos(V_true)), CAND), Zt, 'V true')[0]['all']
arms['U true, Vhat'] = twin_eval(stack(with_(taste=np.einsum('bd,bkd->bk', U_true[U], TR['Vhat'][Cv])), CAND), Zt, 'U true')[0]['all']
arms['U true, V true'] = twin_eval(stack(with_(taste=np.einsum('bd,bkd->bk', U_true[U], V_true[Cv])), CAND), Zt, 'U,V true')[0]['all']
arms['exposure true (pi_u, e_u, f, groups)'] = twin_eval(stack(with_(**true_expo), CAND), Zt, 'expo true')[0]['all']
arms['exposure true + c_u true'] = twin_eval(stack(with_(**true_expo), CAND), ZT, 'expo+c true')[0]['all']
arms['c_u true'] = twin_eval(Xt, ZT, 'c true')[0]['all']
arms['all true features'] = twin_eval(stack(with_(taste=np.einsum('bd,bkd->bk', U_true[U], V_true[Cv]), **true_expo), CAND), ZT, 'all true')[0]['all']
arms['oracle p'] = oracle
json.dump(arms, open('docs/R5_LOOP/diag/r6_ceil.json', 'w'), indent=1, default=float)
print('\nceiling arm | global | within | has-click | d global vs estimator')
for k, v in arms.items():
    print(f'{k:40s} | {v[0]:.5f} | {v[1]:.5f} | {v[2]:.5f} | {v[0] - arms["estimator"][0]:+.5f}', flush=True)
guard('end')
