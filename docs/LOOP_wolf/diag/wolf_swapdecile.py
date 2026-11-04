#!/usr/bin/env python3
"""Why does the f24 -> jb015bu03 swap flip between val (C4) and day 6 (C6)? (Marsellus 04:20)
Per side: base0 (without any f24-type term) + g * X, X in {f24, jb}; g picked per house train half (rng(0) event halves, 2 reps) for each arm.
Decile contribution: on each test half, score = arm A (f24) everywhere except rows of evidence decile d, which get arm B (jb) at B's g;
contribution_d = AUC(that) - AUC(all A); averaged over the 4 halves (sums ~ to the total swap delta).
Evidence = log1p(events < cut + warm-up keys) (magpie's R146 z before standardising); deciles on VAL's cutpoints, applied to d6 and eval too.
"""
import numpy as np
T0, DAY, NU, NI = 1737331200, 86400, 54456, 50000
T = np.load('/home/user/cdev/data/train.npz'); E = np.load('/home/user/cdev/data/eval.npz')
hu = np.repeat(T['e_user'].astype(np.int64), np.diff(T['h_off'])); m = T['h_ts'] < T0
k = np.unique((hu[m] * NI + T['h_item'][m]) * (1 << 22) + (T['h_ts'][m] - T0 + 30 * DAY) // 60); nwarm = np.bincount(k // (NI * (1 << 22)), minlength=NU)
def evid(cut):
    return np.log1p(np.bincount(T['e_user'][T['e_ts'] < cut].astype(np.int64), minlength=NU) + nwarm)
def auc(s, y):
    o = np.argsort(s, kind='stable'); yy = y[o]; neg = yy == 0; cn = np.cumsum(neg) - neg
    return float((cn * (yy == 1)).sum() / ((yy == 1).sum() * neg.sum()))
std = lambda v: (v - v.mean()) / v.std()
GR = np.round(np.arange(0, 0.141, 0.005), 3)
def side(name, base0, fA, fB, y, users, cutp):
    N = len(y); Ev = N // 10; rng = np.random.default_rng(0); sp = []
    for _ in range(2):
        h = np.repeat(rng.random(Ev) < 0.5, 10); sp += [h, ~h]
    ev_u = users[::10]; dec_e = np.clip(np.searchsorted(cutp, ev_u, side='right'), 0, 9); dec = np.repeat(dec_e, 10)
    tot, contrib, gs = [], np.zeros(10), []
    for tr in sp:
        te = ~tr
        gA = max(GR, key=lambda g: auc((base0 + g * fA)[tr], y[tr])); gB = max(GR, key=lambda g: auc((base0 + g * fB)[tr], y[tr])); gs.append((gA, gB))
        sA = base0 + gA * fA; sB = base0 + gB * fB; aA = auc(sA[te], y[te]); tot.append(auc(sB[te], y[te]) - aA)
        for d in range(10):
            mix = np.where(dec == d, sB, sA); contrib[d] += (auc(mix[te], y[te]) - aA) / 4
    share = np.bincount(dec_e, minlength=10) / Ev
    print(f'== {name}: swap jb - f24 total {np.mean(tot) * 1e5:+.2f}e-5 (halves {np.round(np.array(tot) * 1e5, 1).tolist()}), g (f24, jb) {gs}')
    print('  decile          ' + ' '.join(f'{d:>6d}' for d in range(10)))
    print('  event share     ' + ' '.join(f'{v:6.3f}' for v in share))
    print('  contrib e-5     ' + ' '.join(f'{v * 1e5:+6.2f}' for v in contrib) + f'   (sum {contrib.sum() * 1e5:+.2f})', flush=True)
    return contrib
# VAL
Z = np.load('/home/user/cdev/adx/pool_rg/pool_r6_rg.npz'); ri = Z['va_rowidx']; yv = Z['y_va'].astype(np.int8)
ev4 = evid(T0 + 4 * DAY); uv = T['r_user'][ri].astype(np.int64); cutp = np.quantile(ev4[uv[::10]], np.linspace(0.1, 0.9, 9))
P5 = np.load('/home/user/br/box2_PROBE_P5_va.npy'); F = np.load('/home/user/br/fm_f24_va.npy').astype(float)
side('VAL (P5 - 0.07 f24)', P5 - 0.07 * F, std(F), std(np.load('/home/user/br/c3/magpie_f24jb015bu03_va.npy').astype(float)), yv, ev4[uv], cutp)
# D6
from scipy.stats import norm, rankdata
rd = np.load('/home/user/br/d6/box5_d6_rows.npy'); yd = T['r_click'][rd].astype(np.int8); ud = T['r_user'][rd].astype(np.int64); ev6 = evid(T0 + 6 * DAY)
b = np.load('/home/user/br/d6/box5_d6_base_va.npy').astype(float).ravel(); b0 = norm.ppf(rankdata(b) / (len(b) + 1)) + 0.02 * std(np.load('/home/user/br/d6m/magpie_d6_r102.npy').astype(float)) + 0.034 * std(np.load('/home/user/work/out/wolf_w6b_d6.npy').astype(float))
side('D6 (box5 family + 0.02 R102 + 0.034 W6b)', b0, std(np.load('/home/user/br/d6m/magpie_d6_f24.npy').astype(float)), std(np.load('/home/user/br/d6m/magpie_d6_jb015bu03.npy').astype(float)), yd, ev6[ud], cutp)
# EVAL share on val cutpoints (evidence at C7 incl. all train events)
ev7 = evid(T0 + 7 * DAY); ue = E['e_user'].astype(np.int64)
print('  EVAL event share (val cutpoints) ' + ' '.join(f'{v:6.3f}' for v in np.bincount(np.clip(np.searchsorted(cutp, ev7[ue], side="right"), 0, 9), minlength=10) / len(ue)))
d6s = np.bincount(np.clip(np.searchsorted(cutp, ev6[ud[::10]], side='right'), 0, 9), minlength=10) / (len(ud) // 10)
print('  D6 event share (val cutpoints)   ' + ' '.join(f'{v:6.3f}' for v in d6s))
print('  val cutpoints (log1p evidence): ' + ' '.join(f'{c:.2f}' for c in cutp))
