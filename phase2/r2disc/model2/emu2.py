# Build train table, held-out real-slate table (he) and candidate table (te) for T; all raw features, no model yet.
import sys, time, hashlib, collections, numpy as np, pandas as pd
from core2 import *
S = 'C:/Users/luka/AppData/Local/Temp/claude/aa3ac8f2a158dced/87e5f0f1-1cd6-4ef3-a3bb-0348b1bbf8d5/scratchpad/'
I = 'C:/Users/luka/Documents/Huawei/phase-2-round-1-input/'
R0 = 1736380800
ev = pd.read_pickle(S + 'r2policy/ev.pkl')
cat = pd.read_csv(I + 'catalog.csv'); VF = dict(zip(cat.itemID, cat.valid_from)); VT = dict(zip(cat.itemID, cat.valid_to))
valid = lambda it, ts: VF.get(it, 9e18) <= ts < VT.get(it, 0)
H = lambda u: int(hashlib.md5(u.encode()).hexdigest(), 16) % 2
Td = float(sys.argv[1]); t0 = time.time(); T = R0 + int(Td * DAY)
tr, G = build_train(ev, R0, T); tr = add_global(tr, G, loo=True)
tr['half'] = tr.user.map(H)
fe = {it: (G['fcl'][it] + 20 * G['mf']) / (G['fsh'][it] + 20) for it in G['fsh'] if G['fsh'][it] >= 100}
hits = [it for it, _ in sorted(fe.items(), key=lambda x: -x[1])[:3]]
lastday = collections.Counter(it for u, E in ev.items() for e in E if e[3] and T - DAY <= e[0] < T for it in e[1])
cons = [it for it, _ in lastday.most_common(3)]
rows = []; meta = []; hrows = []; hmeta = []; eid = 0
for u, E in ev.items():
    us = UState()
    for e in E:
        if e[0] >= T: break
        us.update(e[0], e[1], e[2], e[3], e[5])
    sbar = np.mean(us.pool_sizes) if us.pool_sizes else 4.7
    k = -1
    for (ts, sl, c, pooled, rowid, ours) in E:
        if ts < T: continue
        k += 1
        if c is None: continue
        for it, f in zip(sl, item_feats(us, sl, ts, k)):
            hrows.append(f); hmeta.append((eid, u, ts, it, int(c == it), 0, rowid))
        eid += 1
        cands = [it for it in us.st if valid(it, ts)]
        cands += [it for it in hits + cons if it not in us.st and valid(it, ts)]
        if not cands: continue
        sls = set(sl)
        for it, f in zip(cands, item_feats(us, cands, ts, k)):
            d = us.st.get(it)
            rows.append(f); meta.append((rowid, u, ts, it, int(c == it), 0, int(it in sls), d[1] if d else 0, d[3] if d else 0, sbar))

te = pd.DataFrame(meta, columns=['rowid', 'user', 'ts', 'item', 'y', 'first', 'on_slate', 'nclk', 'last_clk', 'sbar'])
te[RAW] = np.array(rows, dtype=np.float32); te = add_global(te, G, loo=False); te['half'] = te.user.map(H)
he = pd.DataFrame(hmeta, columns=['eid', 'user', 'ts', 'item', 'y', 'first', 'rowid'])
he[RAW] = np.array(hrows, dtype=np.float32); he = add_global(he, G, loo=False); he['half'] = he.user.map(H)
for n, x in [('tr', tr), ('te', te), ('he', he)]: x.to_pickle(f'{n}_T{Td}.pkl')
print('T', Td, 'train', len(tr), tr.eid.nunique(), 'he', len(he), he.eid.nunique(), 'te', len(te), te.rowid.nunique(), 'sec', round(time.time() - t0, 1))
