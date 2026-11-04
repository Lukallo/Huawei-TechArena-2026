#!/usr/bin/env python3
"""Gate for J6W-joint (pre-registered 12:3x): val ADD on BASE (P10 val side), select {0,1} / confirm {2,3}, g per train half (standard AUC),
test-half deltas reported (a) standard, (b) delay-weighted (vincent_delayw_va 0cdf0336), (c) activity-weighted (WACT file if given);
500-event bootstrap on the confirm halves for each. Column = std(log mean_seeds p)."""
import os, glob, numpy as np
BASE = os.environ.get('BASE', '/home/user/br/box2_PROBE_P10_va.npy'); WACT = os.environ.get('WACT')
y = np.load('/home/user/cdev/adx/pool_rg/pool_r6_rg.npz')['y_va'].astype(np.int8); N = len(y); E = N // 10
fs = sorted(glob.glob('/home/user/work/j6w6b/raw_va_s*.npy')); p = np.mean([np.load(f).astype(float) for f in fs], 0); l = np.log(p + 1e-12); c = (l - l.mean()) / l.std()
np.save('/home/user/work/j6w6b/jw_va.npy', c.astype(np.float32)); print('seeds', len(fs))
b = np.load(BASE).astype(float); W = {'std': np.ones(N), 'delay': np.load('/home/user/br/vincent_delayw_va.npy').astype(float)}
if WACT: W['activity'] = np.load(WACT).astype(float)
def wauc(s, w):
    o = np.argsort(s, kind='stable'); q = y[o]; ww = w[o]; wn = ww * (q == 0); wp = ww * (q == 1); return float((wp * (np.cumsum(wn) - wn)).sum() / (wp.sum() * wn.sum()))
rng = np.random.default_rng(0); sp = []
for _ in range(2):
    h = np.repeat(rng.random(E) < 0.5, 10); sp += [h, ~h]
GR = np.round(np.arange(0, 0.121, 0.005), 3); ones = np.ones(N)
gs = []
for tr in sp:
    m = tr.astype(float); gs.append(max(GR, key=lambda g: wauc(b + g * c, m)))
for nm, w in W.items():
    d = []; bs = []
    for h, (tr, g) in enumerate(zip(sp, gs)):
        te = (~tr).astype(float) * w; d.append(wauc(b + g * c, te) - wauc(b, te))
        if h >= 2:
            ev = np.flatnonzero(~tr[::10]); rb = np.random.default_rng(h); v = []
            for _ in range(500):
                cnt = np.zeros(E); np.add.at(cnt, rb.choice(ev, len(ev)), 1); ww = np.repeat(cnt, 10) * w; v.append(wauc(b + g * c, ww) - wauc(b, ww))
            bs.append(np.array(v))
    d = np.array(d) * 1e5; bc = (bs[0] + bs[1]) / 2
    print(f'{nm:8s}: select {d[:2].mean():+.2f} [{d[0]:+.1f} {d[1]:+.1f}] | confirm {d[2:].mean():+.2f} [{d[2]:+.1f} {d[3]:+.1f}] e-5, confirm P {np.mean(bc > 0):.3f} p10 {np.percentile(bc, 10) * 1e5:+.2f}e-5 | g {gs}', flush=True)
F = np.load('/home/user/br/fm_f24_va.npy'); Wb = np.load('/home/user/work/out/wolf_w6b_va.npy'); J6 = np.load('/home/user/br/box1_j6n16_va.npy')
print('corr f24 %.3f W6b %.3f J6 %.3f; between-var share %.3f' % (np.corrcoef(c, F)[0, 1], np.corrcoef(c, Wb)[0, 1], np.corrcoef(c, J6)[0, 1], np.repeat(c.reshape(-1, 10).mean(1), 10).var()))
