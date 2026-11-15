# j1b: sensitivity of round-1 picks to m (does the miss term ever bite?), and repeat-exposure stats of pre-round history.
import numpy as np, pandas as pd
exec(open('j1.py').read().split('rows = []')[0])
from collections import Counter
mc = Counter(); rep = 0; tot = 0; nshow_clicked = []
for u, E in ev.items():
    H = [(t, s, c) for (t, s, c, r1, rid, o) in E if not r1]
    T = [(t, s, c) for (t, s, c, r1, rid, o) in E if r1]
    if not H or not T: continue
    st = state(H)
    if not st[0]: continue
    sh = Counter(ci for t, s, c in H for ci in set(s)); tot += len(sh); rep += sum(v > 1 for v in sh.values())
    for t, s, c in T:
        if t >= t_early: continue
        base = pick(st, t, 0.1)[0]
        for m in (0.0, 0.2, 0.5, 1.0, 3.0):
            mc[m] += pick(st, t, m)[0] != base
        mc['n'] += 1
print('pre-round history: distinct user-items', tot, 'shown >1 time', rep, f'({rep/tot*100:.2f} %)')
print('early warm rows', mc['n'], '; rows whose pick differs from m=0.1 at m =', {k: v for k, v in mc.items() if k != 'n'})
