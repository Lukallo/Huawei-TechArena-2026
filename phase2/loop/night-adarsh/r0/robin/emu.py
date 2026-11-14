# Emulation: train conditional logit on pooled round-1 events before T, test on clicked round-1 rows >= T.
import sys, time, hashlib, collections, numpy as np, pandas as pd
sys.path.insert(0, '.')
from core import *
S = 'C:/Users/luka/AppData/Local/Temp/claude/aa3ac8f2a158dced/87e5f0f1-1cd6-4ef3-a3bb-0348b1bbf8d5/scratchpad/'
I = 'C:/Users/luka/Documents/Huawei/phase-2-round-1-input/'
R0 = 1736380800
ev = pd.read_pickle(S + 'r2policy/ev.pkl')
cat = pd.read_csv(I + 'catalog.csv'); VF = dict(zip(cat.itemID, cat.valid_from)); VT = dict(zip(cat.itemID, cat.valid_to))
valid = lambda it, ts: VF.get(it, 9e18) <= ts < VT.get(it, 0)

for Td in [float(a) for a in sys.argv[1:]] or [4.0]:
    t0 = time.time(); T = R0 + int(Td * DAY)
    tr, G = build_train(ev, R0, T); G = finalize_G(G); tr = add_global(tr, G, loo=True)
    model = clogit(tr[FEATS].values.astype(float), tr.y.values.astype(float), tr.eid.values)
    print('T', Td, 'train rows', len(tr), 'events', tr.eid.nunique(), 'fit s', round(time.time() - t0, 1))
    print(dict(zip(FEATS, model[0].round(2))))
    v_tr = utility(tr[FEATS].values.astype(float), model)
    e_new = float(np.exp(v_tr[tr.never.values == 1]).mean())
    # hits / consensus
    fe = {it: (G['fcl'][it] + 20 * G['mf']) / (G['fsh'][it] + 20) for it in G['fsh'] if G['fsh'][it] >= 100}
    hits = [it for it, _ in sorted(fe.items(), key=lambda x: -x[1])[:3]]
    lastday = collections.Counter()
    for u, E in ev.items():
        for e in E:
            if e[3] and T - DAY <= e[0] < T:
                for it in e[1]: lastday[it] += 1
    cons = [it for it, _ in lastday.most_common(3)]
    print('hits', [round(fe[h], 3) for h in hits], 'cons share', [round(lastday[c] / sum(1 for u in ev for e in ev[u] if e[3] and T - DAY <= e[0] < T), 3) for c in cons])
    # test candidates
    rows = []
    for u, E in ev.items():
        us = UState()
        for e in E:
            if e[0] >= T: break
            us.update(e[0], e[1], e[2], e[3], e[5])
        sbar = np.mean(us.pool_sizes) if us.pool_sizes else 4.7
        for (ts, sl, c, pooled, rowid, ours) in E:
            if ts < T or c is None: continue
            cands = [it for it in us.st if valid(it, ts)]
            extra = [it for it in hits + cons if it not in us.st and valid(it, ts)]
            cands += extra
            if not cands: continue
            F = item_feats(us, cands, ts)
            sls = set(sl)
            for it, f in zip(cands, F):
                d = us.st.get(it)
                rows.append((rowid, u, ts, it, int(c == it), 0, int(it in sls), d[1] if d else 0, d[3] if d else 0, sbar, int(it in hits), int(it in cons)) + f)
    te = pd.DataFrame(rows, columns=['rowid', 'user', 'ts', 'item', 'y', 'first', 'on_slate', 'nclk', 'last_clk', 'sbar', 'hit', 'cons'] + RAW)
    te = add_global(te, G, loo=False)
    te['v'] = utility(te[FEATS].values.astype(float), model)
    te['half'] = te.user.map(lambda u: int(hashlib.md5(u.encode()).hexdigest(), 16) % 2)
    te.to_pickle(f'te_T{Td}.pkl'); pd.to_pickle(dict(e_new=e_new, model=model, hits=hits, cons=cons), f'meta_T{Td}.pkl')
    print('test cand rows', len(te), 'rows', te.rowid.nunique(), 'time', round(time.time() - t0, 1))
