# Build per-(row, candidate) table for frame T: warm clicked test rows, candidates = valid past clicks.
# usage: python build.py 1 2 3 4  -> cand_T{T}.pkl, rows_T{T}.pkl (own copy with r3/r3t picks)
import sys, time, collections, bisect, numpy as np, pandas as pd
H = 'C:/ta/night-adarsh/phase2/loop/night-adarsh/r0/robin/'; O = 'C:/ta/night-adarsh/phase2/loop/night-adarsh/r1/luffy/'
sys.path.insert(0, H)
import bestresp_r3 as br
R0 = 1736380800; DAY = 86400
ev = pd.read_pickle(H + 'ev.pkl')
cat = pd.read_parquet('C:/ta/data/r1in/catalog.parquet', columns=['itemID', 'valid_from', 'valid_to'])
cv = dict(zip(cat.itemID, zip(cat.valid_from, cat.valid_to)))
valid = lambda it, ts: (lambda v: v is not None and v[0] <= ts < v[1])(cv.get(it))
R3 = dict(mode='rival', rival_thr=0.7, tie_decay=0.95, tie_consensus=0.0)
for Td in [float(a) for a in sys.argv[1:]]:
    T = R0 + int(Td * DAY); t0 = time.time()
    fb = []; own = {}; test = []
    for u, E in ev.items():
        for k, (ts, sl, c, r1, rowid, ours) in enumerate(E):
            if ts < T:
                eid = rowid or f'{u}_{k}'
                fb.append(dict(user_id=u, timestamp=ts, displayed_items=list(sl), clicked_item=c, event_id=eid))
                if ours: own[eid] = ours
            elif r1 and c is not None:
                test.append((rowid, u, ts, frozenset(sl), c, ours))
    xp = [(r[0], r[1], r[2]) for r in test]
    anc = br.pick(fb, cv, xp, mode='shipped')
    r3 = br.pick(fb, cv, xp, own_prev=own, **R3); d3 = br.LAST['d'][['rowid', 'item', 'f_pool', 'p']].copy()
    r3t = br.pick(fb, cv, xp, own_prev=own, mode='shipped', tie_decay=0.95)
    # per-user history state
    st = {}
    for u, E in ev.items():
        ck = collections.defaultdict(list); nev = 0; shown = collections.Counter()
        for (ts, sl, c, r1, rowid, ours) in E:
            if ts >= T: break
            nev += 1
            for i in sl: shown[i] += 1
            if c: ck[c].append((ts, nev))
        st[u] = (ck, nev, shown)
    rows = []; cands = []
    for (rowid, u, ts, sl, c, ours) in test:
        if rowid not in anc: continue
        ck, nev, shown = st[u]
        rows.append((rowid, u, ts, sl, c, ours, anc[rowid], r3.get(rowid), r3t.get(rowid), nev, sum(len(v) for v in ck.values())))
        for it, L in ck.items():
            if not valid(it, ts): continue
            cts = np.array([a for a, _ in L]); idx = np.array([b for _, b in L])
            cands.append((rowid, it, len(L), cts.max(), cts.min(), float((0.95 ** (nev - idx)).sum()), shown[it],
                          cv[it][0], cv[it][1], int(it in sl), int(it == c), tuple(cts)))
    R = pd.DataFrame(rows, columns='rowid u ts slate click ours anc r3 r3t nev nclk'.split())
    C = pd.DataFrame(cands, columns='rowid item n last first dsum nshow vf vt onsl y cts'.split())
    C = C.merge(d3, on=['rowid', 'item'], how='left')
    R['T'] = Td; R.to_pickle(O + f'rows_T{Td}.pkl'); C.to_pickle(O + f'cand_T{Td}.pkl')
    print(f'T={Td}: warm rows {len(R)} cands {len(C)} ({time.time()-t0:.0f}s)', flush=True)
