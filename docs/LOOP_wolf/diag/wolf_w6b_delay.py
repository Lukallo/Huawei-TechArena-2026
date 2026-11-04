#!/usr/bin/env python3
"""Is W6b's g right for eval's delay mix? (Marsellus 04:45). Delay bucket = event day since the cut (val: 0/1/2 after C4; d6: day 0 after C6).
(a) per bucket: W6b's contribution at the global g (switch W6b on only in that bucket vs base without W6b), and the bucket-g refit
    (g_d picked on the train half with the other buckets at the global g; test delta vs global g everywhere), 4 house halves.
(b) pre-registered linear g(day) = a + b * day: (a, b) grid-fitted on FULL val, then read on d6 (day 0 -> g = a) vs g = 0.034 and vs refit.
VAL base = P5 - 0.034 W6b; D6 base = box5 family + 0.07 f24 + 0.02 R102 (A side of R152).
"""
import numpy as np
from scipy.stats import norm, rankdata
T0, DAY = 1737331200, 86400
T = np.load('/home/user/cdev/data/train.npz'); std = lambda v: (v - v.mean()) / v.std()
def auc(s, y):
    o = np.argsort(s, kind='stable'); yy = y[o]; neg = yy == 0; cn = np.cumsum(neg) - neg
    return float((cn * (yy == 1)).sum() / ((yy == 1).sum() * neg.sum()))
GR = np.round(np.arange(0, 0.151, 0.005), 3)
def halves(N):
    E = N // 10; rng = np.random.default_rng(0); sp = []
    for _ in range(2):
        h = np.repeat(rng.random(E) < 0.5, 10); sp += [h, ~h]
    return sp
def run(name, base, z, y, day, gref):
    sp = halves(len(y)); days = np.unique(day); print(f'== {name}: rows {len(y):,}; day shares ' + ' '.join(f'd{d} {np.mean(day == d):.3f}' for d in days))
    gl = []
    for tr in sp: gl.append(max(GR, key=lambda g: auc((base + g * z)[tr], y[tr])))
    print(f'  global g per half {gl}')
    for d in days:
        cont, ref, gds = [], [], []
        for tr, g in zip(sp, gl):
            te = ~tr; s_all = base + g * z; s_off = np.where(day == d, base, s_all)
            cont.append(auc(s_all[te], y[te]) - auc(s_off[te], y[te]))
            gd = max(GR, key=lambda q: auc(np.where(day == d, base + q * z, s_all)[tr], y[tr])); gds.append(gd)
            ref.append(auc(np.where(day == d, base + gd * z, s_all)[te], y[te]) - auc(s_all[te], y[te]))
        print(f'  day {d}: W6b contribution at global g {np.mean(cont) * 1e5:+.2f}e-5 {np.round(np.array(cont) * 1e5, 1).tolist()} | '
              f'bucket g {gds} -> refit gain {np.mean(ref) * 1e5:+.2f}e-5 {np.round(np.array(ref) * 1e5, 1).tolist()}', flush=True)
    return gl
# VAL
Z = np.load('/home/user/cdev/adx/pool_rg/pool_r6_rg.npz'); ri = Z['va_rowidx']; yv = Z['y_va'].astype(np.int8)
W = std(np.load('/home/user/work/out/wolf_w6b_va.npy').astype(float)); P5 = np.load('/home/user/br/box2_PROBE_P5_va.npy')
dv = ((T['e_ts'][T['r_ev'][ri]] - (T0 + 4 * DAY)) // DAY).astype(int)
bv = P5 - 0.034 * W; run('VAL', bv, W, yv, dv, 0.034)
# (b) linear g(day) fitted on FULL val (pre-registered form), grid a in GR, b in [-0.03, 0.03]
best = max(((a, b) for a in GR for b in np.round(np.arange(-0.03, 0.031, 0.005), 3)), key=lambda ab: auc(bv + (ab[0] + ab[1] * dv) * W, yv))
print(f'  linear g(day) fitted on val: a {best[0]}, b {best[1]} -> g(day 0/1/2) = {[round(best[0] + best[1] * d, 3) for d in range(3)]}; eval days 0-6 -> {[round(max(0, best[0] + best[1] * d), 3) for d in range(7)]}')
for lab, gg in (('0.034 flat', 0.034 + 0 * dv), ('linear', best[0] + best[1] * dv)):
    print(f'    val in-sample {lab}: {(auc(bv + gg * W, yv) - auc(bv, yv)) * 1e5:+.2f}e-5 vs no W6b')
# D6
rd = np.load('/home/user/br/d6/box5_d6_rows.npy'); yd = T['r_click'][rd].astype(np.int8)
b = np.load('/home/user/br/d6/box5_d6_base_va.npy').astype(float).ravel()
bd = norm.ppf(rankdata(b) / (len(b) + 1)) + 0.07 * std(np.load('/home/user/br/d6m/magpie_d6_f24.npy').astype(float)) + 0.02 * std(np.load('/home/user/br/d6m/magpie_d6_r102.npy').astype(float))
Wd = std(np.load('/home/user/work/out/wolf_w6b_d6.npy').astype(float)); dd = ((T['e_ts'][T['r_ev'][rd]] - (T0 + 6 * DAY)) // DAY).astype(int)
gl = run('D6', bd, Wd, yd, dd, 0.034)
sp = halves(len(yd))
for lab, g in (('flat 0.034', 0.034), (f'linear a = {best[0]}', best[0])):
    d_ = [auc((bd + g * Wd)[~tr], yd[~tr]) - auc(bd[~tr], yd[~tr]) for tr in sp]
    print(f'  D6 read, fixed g {lab}: {np.mean(d_) * 1e5:+.2f}e-5 {np.round(np.array(d_) * 1e5, 1).tolist()}')
