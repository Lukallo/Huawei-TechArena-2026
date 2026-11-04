#!/usr/bin/env python3
"""Root-cause (Marsellus 12:40, item 4): does a J6-type within-slate posterior column carry to eval's delay mix?
(a) VAL: J6-n16's contribution on P5 per delay day since C4 (switch J6 on only in that day's events at the global g), 4 house halves; same for
    W6b (reference) and f24. (b) Support table, va vs ev, by delay day since the side's cut: within-event sd of the RAW (pre-std) signal
    proxy = per-event sd of the column, corr with f24 / W6b per day."""
import numpy as np
T0, DAY = 1737331200, 86400
T = np.load('/home/user/cdev/data/train.npz'); E = np.load('/home/user/cdev/data/eval.npz')
def auc(s, y):
    o = np.argsort(s, kind='stable'); q = y[o]; neg = q == 0; cn = np.cumsum(neg) - neg; return float((cn * (q == 1)).sum() / ((q == 1).sum() * neg.sum()))
std = lambda v: (v - v.mean()) / v.std()
Z = np.load('/home/user/cdev/adx/pool_rg/pool_r6_rg.npz'); ri = Z['va_rowidx']; y = Z['y_va'].astype(np.int8)
P5 = np.load('/home/user/br/box2_PROBE_P5_va.npy'); dv = ((T['e_ts'][T['r_ev'][ri]] - (T0 + 4 * DAY)) // DAY).astype(int)
cols = {'J6n16': std(np.load('/home/user/br/box1_j6n16_va.npy').astype(float)), 'W6b': std(np.load('/home/user/work/out/wolf_w6b_va.npy').astype(float)),
        'f24': std(np.load('/home/user/br/fm_f24_va.npy').astype(float))}
E4 = len(y) // 10; rng = np.random.default_rng(0); sp = []
for _ in range(2):
    h = np.repeat(rng.random(E4) < 0.5, 10); sp += [h, ~h]
GR = np.round(np.arange(0, 0.101, 0.005), 3)
print('VAL day shares', np.round(np.bincount(dv) / len(dv), 3).tolist())
for nm, c in cols.items():
    out = {d: [] for d in range(3)}; tot = []
    for tr in sp:
        te = ~tr; g = max(GR, key=lambda q: auc((P5 + q * c)[tr], y[tr])); s_all = P5 + g * c; a0 = auc(P5[te], y[te]); tot.append(auc(s_all[te], y[te]) - a0)
        for d in range(3): out[d].append(auc(np.where(dv == d, s_all, P5)[te], y[te]) - a0)
    print(f'{nm:6s} ADD on P5 total {np.mean(tot) * 1e5:+.2f}e-5 | per day (switch on only that day): ' + '  '.join(f'd{d} {np.mean(out[d]) * 1e5:+.2f} {np.round(np.array(out[d]) * 1e5, 1).tolist()}' for d in range(3)), flush=True)
# support table
ev_r = E['r_ev']; de = ((E['e_ts'][ev_r] - (T0 + 7 * DAY)) // DAY).astype(int)
J6e = np.load('/home/user/br/box1_j6n16_ev.npy').astype(float); F24e = np.load('/home/user/br/fm_f24_ev.npy').astype(float); We = np.load('/home/user/work/out/wolf_w6b_ev.npy').astype(float)
o = np.argsort(ev_r, kind='stable'); J6eg = J6e[o].reshape(-1, 10); deg = de[o].reshape(-1, 10)[:, 0]
J6vg = cols['J6n16'].reshape(-1, 10); dvg = dv.reshape(-1, 10)[:, 0]
print('EVAL day shares', np.round(np.bincount(deg) / len(deg), 3).tolist())
print('per-event sd of J6 column (within-slate spread), by day:  VAL ' + ' '.join(f'd{d} {J6vg[dvg == d].std(1).mean():.3f}' for d in range(3)) + ' | EVAL ' + ' '.join(f'd{d} {J6eg[deg == d].std(1).mean():.3f}' for d in range(7)))
F24eg = std(F24e)[o].reshape(-1, 10); Weg = std(We)[o].reshape(-1, 10); F24vg = cols['f24'].reshape(-1, 10); Wvg = cols['W6b'].reshape(-1, 10)
wc = lambda a, b: np.mean([np.corrcoef(a[i] - a[i].mean(), b[i] - b[i].mean())[0, 1] for i in range(min(len(a), 6000))])
print('within-event corr(J6, f24) by day: VAL ' + ' '.join(f'd{d} {wc(J6vg[dvg == d], F24vg[dvg == d]):.3f}' for d in range(3)) + ' | EVAL ' + ' '.join(f'd{d} {wc(J6eg[deg == d], F24eg[deg == d]):.3f}' for d in range(7)))
print('within-event corr(J6, W6b) by day: VAL ' + ' '.join(f'd{d} {wc(J6vg[dvg == d], Wvg[dvg == d]):.3f}' for d in range(3)) + ' | EVAL ' + ' '.join(f'd{d} {wc(J6eg[deg == d], Weg[deg == d]):.3f}' for d in range(7)))
