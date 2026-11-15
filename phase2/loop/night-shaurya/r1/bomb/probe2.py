"""probe2.py - bomb finder r1, H-A "round regime": the user's favourite for THIS round is the one of the latest
round, not of the whole history. missdecay computed on time-decayed clicks/displays (half-life hl days, measured
back from the round start). Leak-free: only pre-round events (h.events, all < round start) and the row timestamp
(validity). No label enters any pick.  Usage: python probe2.py [sel|conf]
"""
import sys
sys.path.insert(0, r"C:/ta/night-shaurya/phase2/loop/night-shaurya/r0/analyst")
import numpy as np, pandas as pd
import score_warm as sw

pd.set_option('display.width', 250)
D = sw.data()
T0 = sw.R2_START
CACHE = {}


def dstats(h, hl):
    key = (id(h), hl)
    st = CACHE.get(key)
    if st is not None:
        return st
    st = {}
    for j, (ts, items, c) in enumerate(h.events):
        w = 0.5 ** ((T0 - ts) / 86400.0 / hl) if hl else 1.0
        ds = set(items)
        if c is not None:
            ds.add(c)
        for it in ds:
            d = st.get(it)
            if d is None:
                d = st[it] = [0.0, 0.0, 0.0, -1]
            d[1] += w
            if d[0] > 0 and it != c:
                d[2] += 1          # since stays a raw count (exposure counter, research2 finding 1)
        if c is not None:
            d = st[c]; d[0] += w; d[2] = 0; d[3] = j
    CACHE[key] = st
    return st


def mk(hl, m=0.1, d=0.1):
    def f(h, ts, valid):
        best, bs = None, None
        for it, (c, s, since, lj) in dstats(h, hl).items():
            if c <= 0 or not valid(it, ts):
                continue
            num = c - m * (s - c)
            sc = (num / (1.0 + d * since) if num > 0 else num, lj)
            if bs is None or sc > bs:
                best, bs = it, sc
        return best
    return f


if __name__ == '__main__':
    split = 'confirm d4-5' if 'conf' in sys.argv else 'select d1-3'
    hls = [float(a) for a in sys.argv[2:]] if len(sys.argv) > 2 else [0, 2, 4, 8, 16]
    for hl in hls:
        res = sw.score(mk(hl))
        r = res.loc[[split], ['rows', 'differ', 'onslate', 'LB', 'LB_ref', 'dLB', 'seLB', 'z', 'h2h_n', 'h2h_d', 'se_h2h']]
        print(f'--- decayed missdecay hl={hl} d'); print(r.to_string()); sys.stdout.flush()
    print('DONE')
