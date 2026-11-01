# Discoverer round 10: time drift of appeal, real vs twin v3 (static appeal), label-on-label, fresh rows only.
#   F2 group x day: CTR residual vs impression-share residual (supply), and day-to-day persistence
#   F5 item x day: CTR residual persistence (lag 1, lag 2) for items with enough impressions on both days,
#      residual vs the item's CTR on the other days (leave-both-out)
#   F5b item x day: CTR residual vs the item's same-day impression-share residual (supply saturation)
#   F6 item age: CTR vs days since the item's first impression (residual to the item's own mean), real vs twin
# Run from the repo root.
import os, sys, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from r6_common import *

R = load_real(); cand, Yr, eu, ets, hoff, hitem = (R[k] for k in ('cand', 'Y', 'eu', 'ets', 'hoff', 'hitem')); del R
nE = len(eu); REPr, _ = rep_flags(cand, hoff, hitem); del hitem, hoff
TW = np.load('data/twin_v3/twin.npz'); TR = np.load('data/twin_v3/truth.npz'); lab = TR['lab']
W = {'real': (cand, Yr.astype(bool), REPr), 'twin': (TW['C'], TW['y'].astype(bool), TW['rep'])}; del TW
day_e = ((ets - T0) // DAY).clip(-1, 6)
lgt = lambda c, n: np.log((c + 0.5) / (n - c + 0.5))

for wn, (C, Y, REP) in W.items():
    fr = ~REP.ravel(); fi = C.ravel()[fr]; fy = Y.ravel()[fr].astype(float); fd = np.repeat(day_e, 10)[fr]
    ok = fd >= 0; fi, fy, fd = fi[ok], fy[ok], fd[ok]; ND = 7
    # ---- F2 group x day
    g = lab[fi]; m = g >= 0
    n = np.bincount(g[m] * ND + fd[m], minlength=K * ND).reshape(K, ND).astype(float)
    c = np.bincount(g[m] * ND + fd[m], weights=fy[m], minlength=K * ND).reshape(K, ND)
    ctr_res = lgt(c, n) - lgt(c.sum(1, keepdims=True), n.sum(1, keepdims=True)) - (lgt(c.sum(0), n.sum(0)) - lgt(c.sum(), n.sum()))[None]
    sh_res = np.log(n / n.sum(0, keepdims=True)) - np.log(n.sum(1, keepdims=True) / n.sum())
    print(f'F2 {wn}: corr(group-day CTR residual, impression-share residual) {np.corrcoef(ctr_res.ravel(), sh_res.ravel())[0, 1]:+.3f}; '
          f'sd CTR res {ctr_res.std():.4f}, sd share res {sh_res.std():.4f}; lag-1 share-res corr '
          f'{np.mean([np.corrcoef(sh_res[:, d], sh_res[:, d + 1])[0, 1] for d in range(ND - 1)]):+.3f}')
    # ---- F5 item x day persistence
    ni = np.bincount(fi * ND + fd, minlength=NI * ND).reshape(NI, ND).astype(float)
    ci = np.bincount(fi * ND + fd, weights=fy, minlength=NI * ND).reshape(NI, ND)
    nt, ct = ni.sum(1), ci.sum(1)
    for lag in (1, 2, 3):
        rs, ws = [], []
        for d in range(ND - lag):
            e = d + lag; mm = (ni[:, d] >= 150) & (ni[:, e] >= 150) & (nt - ni[:, d] - ni[:, e] >= 300)
            rest_c, rest_n = ct - ci[:, d] - ci[:, e], nt - ni[:, d] - ni[:, e]
            r1 = lgt(ci[mm, d], ni[mm, d]) - lgt(rest_c[mm], rest_n[mm]); r2 = lgt(ci[mm, e], ni[mm, e]) - lgt(rest_c[mm], rest_n[mm])
            # remove the day main effect
            r1 -= r1.mean(); r2 -= r2.mean()
            rs.append(np.corrcoef(r1, r2)[0, 1]); ws.append(mm.sum())
        print(f'F5 {wn}: item CTR residual corr, lag {lag}: {np.average(rs, weights=ws):+.4f} (items/day pair ~{int(np.mean(ws))})')
    # ---- F5b supply: item's same-day impression share vs its CTR residual
    mm_all = []
    for d in range(ND):
        mm = (ni[:, d] >= 150) & (nt - ni[:, d] >= 300)
        r = lgt(ci[mm, d], ni[mm, d]) - lgt(ct[mm] - ci[mm, d], nt[mm] - ni[mm, d]); r -= r.mean()
        s = np.log(ni[mm, d] / ni[:, d].sum()) - np.log((nt[mm] - ni[mm, d]) / (nt.sum() - ni[:, d].sum())); s -= s.mean()
        mm_all.append((np.corrcoef(r, s)[0, 1], mm.sum()))
    print(f'F5b {wn}: corr(item-day CTR residual, item-day impression-share residual) '
          f'{np.average([a for a, _ in mm_all], weights=[b for _, b in mm_all]):+.4f}')
    # ---- F6 item age: days since the item's first impression in this world's train slates
    first = np.full(NI, 99, np.int64); np.minimum.at(first, fi, fd)
    age = fd - first[fi]
    # residual to the item's mean CTR (items with >= 100 impressions)
    okk = nt[fi] >= 100; base = (ct / np.maximum(nt, 1))[fi]
    line = []
    for a in range(0, 7):
        s_ = okk & (age == a)
        if s_.sum() > 5000: line.append(f'age {a}d: n {s_.sum():,} CTR/item-mean {fy[s_].mean() / base[s_].mean():.4f}')
    print(f'F6 {wn}: ' + ' | '.join(line))
    # items first seen on day >= 1 (born inside the window): their CTR by age
    born = first[fi] >= 1
    line = []
    for a in range(0, 6):
        s_ = okk & born & (age == a)
        if s_.sum() > 2000: line.append(f'{a}d {fy[s_].mean() / base[s_].mean():.4f} (n {s_.sum():,})')
    print(f'    items born day>=1 ({(first >= 1).sum() - (first == 99).sum():,} items): ' + ' | '.join(line))
log('done')
