# End-to-end check of the drop-in module on the emulation + runtime on the real round-2 input.
import sys, time, json, numpy as np, pandas as pd
sys.path.insert(0, 'orig')
import bestresp as new, bestresp_orig as old
S = 'C:/Users/luka/AppData/Local/Temp/claude/aa3ac8f2a158dced/87e5f0f1-1cd6-4ef3-a3bb-0348b1bbf8d5/scratchpad/'
I = 'C:/Users/luka/Documents/Huawei/phase-2-round-1-input/'
R0 = 1736380800; rng = np.random.default_rng(3)
if sys.argv[1] == 'r2':
    D = 'C:/Users/luka/Documents/Huawei/phase-2-round-2-input'
    j = pd.read_pickle(S + 'labels_r1/joined.pkl'); own = dict(zip(j.event_id, j.ours_sf))
    fb = [json.loads(l) for l in open(f'{D}/feedback.jsonl')]
    cat = pd.read_csv(f'{D}/catalog.csv'); cv = dict(zip(cat.itemID, zip(cat.valid_from, cat.valid_to)))
    xp = list(pd.read_csv(f'{D}/x_pred.csv')[['rowid', 'user_id', 'timestamp']].itertuples(index=False, name=None))
    t0 = time.time(); a = old.pick(fb, cv, xp, own_prev=own, verbose=True); print('orig sec %.1f' % (time.time() - t0))
    for kw in [dict(), dict(feats=new.BASE, lags=(0,)), dict(feats=new.RICH, lags=(0, 1))]:
        t0 = time.time(); b = new.pick(fb, cv, xp, own_prev=own, verbose=True, **kw)
        print({k: (len(v) if k == 'feats' else v) for k, v in kw.items()}, 'sec %.1f' % (time.time() - t0), 'rows', len(b), 'same keys', set(a) == set(b), 'differs from orig mode 4 on %.2f%%' % (100 * np.mean([a[r] != b[r] for r in a])))
    sys.exit()
ev = pd.read_pickle(S + 'r2policy/ev.pkl')
cat = pd.read_csv(I + 'catalog.csv'); cv = dict(zip(cat.itemID, zip(cat.valid_from, cat.valid_to)))
for Td in [float(x) for x in sys.argv[1].split(',')]:
    T = R0 + int(Td * 86400); fb = []; own = {}; xp = []; lab = {}
    for u, E in ev.items():
        for k, (ts, sl, c, r1, rowid, ours) in enumerate(E):
            if ts < T:
                eid = rowid or f'{u}_{k}'; fb.append(dict(user_id=u, timestamp=ts, displayed_items=list(sl), clicked_item=c, event_id=eid))
                if ours: own[eid] = ours
            elif r1:
                xp.append((rowid, u, ts))
                if c is not None: lab[rowid] = (set(sl), c, u)
    res = {'orig': old.pick(fb, cv, xp, own_prev=own), 'shipped': old.pick(fb, cv, xp, mode='shipped', own_prev=own)}
    for name, kw in [('new base lag0', dict(feats=new.BASE, lags=(0,))), ('new default (base lag01)', dict()), ('new RICH lag01', dict(feats=new.RICH, lags=(0, 1)))]:
        t0 = time.time(); res[name] = new.pick(fb, cv, xp, own_prev=own, **kw); print(Td, name, 'sec %.1f' % (time.time() - t0))
    rows = sorted(r for r in res['shipped'] if r in lab); U = np.array([lab[r][2] for r in rows])
    def sc(m):
        it = [res[m].get(r) for r in rows]; return np.array(it, dtype=object), np.array([i in lab[r][0] for i, r in zip(it, rows)]), np.array([i == lab[r][1] for i, r in zip(it, rows)])
    for ref in ['shipped', 'orig']:
        bi, bo, bw = sc(ref)
        print(f'T={Td} n={len(rows)} reference {ref}: onslate {bo.mean()*100:.2f} os_score {bw.sum()/bo.sum()*100:.2f} LB {bw.mean()*100:.2f}')
        for m in res:
            if m in ('shipped', ref): continue
            mi, mo, mw = sc(m); both = mo & bo & (mi != bi)
            g = pd.DataFrame(dict(u=U, dl=mw.astype(float) - bw, dh=np.where(both, mw.astype(float) - bw, 0), nb=both)).groupby('u').sum().assign(n=pd.Series(U).value_counts())[['dl', 'dh', 'nb', 'n']].values
            bs = np.array([(lambda s: (s[0] / s[3], s[1] / max(s[2], 1)))(g[rng.integers(0, len(g), len(g))].sum(0)) for _ in range(300)]).std(0) * 100
            hd = (mw[both].mean() - bw[both].mean()) * 100 if both.sum() else float('nan')
            print(f'  {m}: differ {np.mean(mi != bi)*100:.1f}% onslate {mo.mean()*100:.2f} os_score {mw.sum()/mo.sum()*100:.2f} LB {mw.mean()*100:.2f} dLB {(mw.mean()-bw.mean())*100:+.2f} (SE {bs[0]:.2f}) h2h n={both.sum()} d {hd:+.1f} (SE {bs[1]:.1f})')
