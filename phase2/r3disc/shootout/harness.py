"""Common harness: build per-row candidate stats for each test bed, score policies exactly (pick == clicked; off-slate = loss).
Beds: b1 = realised round 2 (history = round-2 input feedback); b2_T = round-3 emulation (history = feedback + r2 events < day T);
b3_T = round-2 emulation in round 1 (history = pre-round + r1 events < day T; T=0 is realised round 1)."""
import pickle, collections, hashlib, numpy as np
from load import R1_0, R2_0, R2_1, DAY
D = pickle.load(open('ev.pkl', 'rb'))
EV, CAT, OURS = D['ev'], D['cat'], D['ours']
UE = collections.defaultdict(list)
for e in EV: UE[e[0]].append(e)
HALF = {u: int(hashlib.md5(u.encode()).hexdigest(), 16) % 2 for u in UE}
BEDS = [('b1', R2_0, R2_1, '2')] + [(f'b2_T{T}', R2_0 + T * DAY, R2_1, '2') for T in (1, 2, 3, 4)] + \
       [(f'b3_T{T}', R1_0 + T * DAY, R2_0, '1') for T in (0, 1, 2, 3, 4)]


def user_state(evs, cut):
    """item -> [c, s, lastk, since, dec, pshows, beat Counter, lost Counter]; plus npool"""
    st = {}; npool = 0; hist = [e for e in evs if e[1] < cut]; N = len(hist)
    for k, (u, ts, eid, items, c) in enumerate(hist):
        pooled = ts >= R1_0; ours = OURS.get((u, ts))
        if pooled: npool += 1
        for it in items:
            s = st.get(it)
            if s is None: s = st[it] = [0, 0, -1, 0, 0.0, 0, collections.Counter(), collections.Counter()]
            s[1] += 1
            if pooled and it != ours: s[5] += 1
            if it == c:
                s[0] += 1; s[2] = k; s[3] = 0; s[4] += 0.95 ** (N - 1 - k)
                for j in items:
                    if j != it: s[6][j] += 1
            else:
                s[3] += 1
                if c is not None: s[7][c] += 1
    return st, npool


def build(bed):
    name, cut, end, r = bed; CV = CAT[r]; rows = []; cache = {}
    for e in EV:
        u, ts, eid, items, c = e
        if not (cut <= ts < end) or c is None: continue
        if u not in cache: cache[u] = user_state(UE[u], cut)
        st, npool = cache[u]
        cands = [i for i, s in st.items() if s[0] > 0 and i in CV and CV[i][0] <= ts < CV[i][1]]
        if not cands: continue
        rows.append(dict(u=u, half=HALF[u], slate=set(items), win=c, day=(ts - cut) / DAY,
                         C=[(i,) + tuple(st[i][:6]) + (st[i][5] / npool if npool else 0.0, st[i][6], st[i][7]) for i in cands]))
    return name, rows
# cand tuple: (item, c, s, lastk, since, dec, pshows, fpool, beat, lost)

if __name__ == '__main__':
    out = {}
    for b in BEDS:
        n, rows = build(b); out[n] = rows; print(n, len(rows), flush=True)
    pickle.dump(out, open('rows.pkl', 'wb'))
