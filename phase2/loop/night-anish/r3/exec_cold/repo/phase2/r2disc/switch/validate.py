# End-to-end check of bestresp.py on the emulation: feedback = pre-round + round-1 events < T, x_pred = round-1 clicked rows >= T.
import sys, time, hashlib, numpy as np, pandas as pd
import bestresp
S = 'C:/Users/luka/AppData/Local/Temp/claude/aa3ac8f2a158dced/87e5f0f1-1cd6-4ef3-a3bb-0348b1bbf8d5/scratchpad/'
I = 'C:/Users/luka/Documents/Huawei/phase-2-round-1-input/'
R0 = 1736380800; rng = np.random.default_rng(3)
ev = pd.read_pickle(S + 'r2policy/ev.pkl')
cat = pd.read_csv(I + 'catalog.csv'); cv = dict(zip(cat.itemID, zip(cat.valid_from, cat.valid_to)))
use_own = len(sys.argv) > 2 and sys.argv[2] == 'own'
for Td in [float(x) for x in sys.argv[1].split(',')]:
    T = R0 + int(Td * 86400)
    fb = []; own = {}; xp = []; lab = {}
    for u, E in ev.items():
        for k, (ts, sl, c, r1, rowid, ours) in enumerate(E):
            if ts < T:
                eid = rowid or f'{u}_{k}'; fb.append(dict(user_id=u, timestamp=ts, displayed_items=list(sl), clicked_item=c, event_id=eid))
                if ours: own[eid] = ours
            elif r1 and c is not None:
                xp.append((rowid, u, ts)); lab[rowid] = (set(sl), c, u)
    res = {}
    for mode in ['shipped', 'model', 'rival']:
        kw = dict(ban_shown=False) if mode == 'rival' else {}
        t0 = time.time(); res[mode] = bestresp.pick(fb, cv, xp, mode='model' if mode == 'rival' else mode, own_prev=own if use_own else None, verbose=(mode != 'shipped'), **kw)
        print(Td, mode, 'rows', len(res[mode]), 'sec %.1f' % (time.time() - t0))
    rows = sorted(res['shipped'])
    U = np.array([lab[r][2] for r in rows])
    def sc(m):
        it = [res[m].get(r) for r in rows]; on = np.array([i in lab[r][0] for i, r in zip(it, rows)]); won = np.array([i == lab[r][1] for i, r in zip(it, rows)])
        return np.array(it, dtype=object), on, won
    bi, bo, bw = sc('shipped')
    print(f'T={Td} own_prev={use_own} warm clicked rows {len(rows)}; shipped: onslate {bo.mean()*100:.2f} os_score {bw.sum()/bo.sum()*100:.2f} LB {bw.mean()*100:.2f}')
    for m in ['model', 'rival']:
        mi, mo, mw = sc(m); both = mo & bo & (mi != bi)
        df = pd.DataFrame(dict(u=U, dl=mw.astype(float) - bw, dh=np.where(both, mw.astype(float) - bw, 0), nb=both)).groupby('u').sum().assign(n=pd.Series(U).value_counts())
        g = df[['dl', 'dh', 'nb', 'n']].values
        bs = np.array([(lambda s: (s[0] / s[3], s[1] / max(s[2], 1)))(g[rng.integers(0, len(g), len(g))].sum(0)) for _ in range(300)]).std(0) * 100
        print(f'  {m}: differ {np.mean(mi != bi)*100:.1f}% onslate {mo.mean()*100:.2f} os_score {mw.sum()/mo.sum()*100:.2f} LB {mw.mean()*100:.2f} dLB {(mw.mean()-bw.mean())*100:+.2f} (SE {bs[0]:.2f}) '
              f'h2h n={both.sum()} {mw[both].mean()*100:.1f} vs {bw[both].mean()*100:.1f} d {(mw[both].mean()-bw[both].mean())*100:+.1f} (SE {bs[1]:.1f})')
