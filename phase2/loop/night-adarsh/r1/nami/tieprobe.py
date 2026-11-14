# Nami r1: tie-break probes among tied top-count valid past clicks, paired vs the round-3 policy.
# usage: python tieprobe.py 3 [4]   (history strictly before R0 + T days; test = clicked round-1 rows >= T)
# Only rows where the r3 pick IS the shipped tie pick and >= 2 items share the top count are changed.
import sys, time, collections, numpy as np, pandas as pd
sys.path.insert(0, 'C:/ta/night-adarsh/phase2/loop/night-adarsh/r0/robin')
import bestresp_r3 as br
H = 'C:/ta/night-adarsh/phase2/loop/night-adarsh/r0/robin/'
R0 = 1736380800; DAY = 86400; B = 300
ev = pd.read_pickle(H + 'ev.pkl')
cat = pd.read_parquet('C:/ta/data/r1in/catalog.parquet', columns=['itemID', 'valid_from', 'valid_to'])
cv = dict(zip(cat.itemID, zip(cat.valid_from, cat.valid_to)))
R3 = dict(mode='rival', rival_thr=0.7, tie_decay=0.95, tie_consensus=0.0)

def boot(users, a, b=None, seed=0):
    rng = np.random.default_rng(seed); x = a.astype(float) - (0 if b is None else b.astype(float))
    g = pd.DataFrame(dict(u=users, x=x)).groupby('u').x.agg(['sum', 'size']).values
    bs = [(lambda s: s[0] / s[1])(g[rng.integers(0, len(g), len(g))].sum(0)) for _ in range(B)]
    return np.std(bs) * 100

def metrics(name, rows, pk, base=None, out=None):
    it = np.array([pk.get(r.rowid) for r in rows], dtype=object)
    on = np.array([i in r.slate for i, r in zip(it, rows)]); won = np.array([i == r.click for i, r in zip(it, rows)])
    U = np.array([r.u for r in rows])
    s = f'  {name:22s} rows {len(rows)} onslate {on.mean()*100:.2f} os_score {won.sum()/max(on.sum(),1)*100:.2f} LB {won.mean()*100:.2f}'
    if base is not None:
        bw = base[1]; dl = (won.mean()-bw.mean())*100; se = boot(U, won, bw)
        both = on & base[2] & (it != base[0]); nd = int((it != base[0]).sum())
        h = (won[both].mean()-bw[both].mean())*100 if both.sum() else 0
        s += f' | dLB {dl:+.3f} (SE {se:.3f}) z {dl/max(se,1e-9):+.2f} changed {nd} h2h n={both.sum()} d {h:+.1f}'
        if out is not None: out.append((name, dl, se, nd, int(both.sum()), h, on.mean()*100))
    print(s, flush=True); return it, won, on

Row = collections.namedtuple('Row', 'rowid u ts slate click')
res_all = {}
for Td in [float(a) for a in sys.argv[1:]] or [3.0]:
    T = R0 + int(Td * DAY); t0 = time.time()
    fb = []; own = {}; test = []
    for u, E in ev.items():
        for k, (ts, sl, c, r1, rowid, ours) in enumerate(E):
            if ts < T:
                eid = rowid or f'{u}_{k}'
                fb.append(dict(user_id=u, timestamp=ts, displayed_items=list(sl), clicked_item=c, event_id=eid))
                if ours: own[eid] = ours
            elif r1 and c is not None:
                test.append(Row(rowid, u, ts, frozenset(sl), c))
    xp = [(r.rowid, r.u, r.ts) for r in test]
    r3 = br.pick(fb, cv, xp, own_prev=own, **R3); d = br.LAST['d'].copy(); ship = br.LAST['ship']
    warm = [r for r in test if r.rowid in ship.index]
    print(f'T={Td}: test {len(test)} warm {len(warm)} ({time.time()-t0:.0f}s)', flush=True)
    # ---- global pooled item stats before T (for LOO subtract the user's own)
    gsh = collections.Counter(); gcl = collections.Counter(); rsh = collections.Counter(); rcl = collections.Counter()
    ush = collections.defaultdict(collections.Counter); ucl = collections.defaultdict(collections.Counter)
    for u, E in ev.items():
        for (ts, sl, c, r1, rowid, ours) in E:
            if ts >= T: break
            if ts >= R0:
                for it in sl:
                    gsh[it] += 1; gcl[it] += (c == it); ush[u][it] += 1; ucl[u][it] += (c == it)
                    if ts >= T - DAY: rsh[it] += 1; rcl[it] += (c == it)
    mg = sum(gcl.values()) / max(sum(gsh.values()), 1)
    def gws(it, u, recent=False):
        if recent: return (rcl[it] + 10 * mg) / (rsh[it] + 10)
        return (gcl[it] - ucl[u][it] + 20 * mg) / (gsh[it] - ush[u][it] + 20)
    # ---- tie rows
    dd = d[d.nclk > 0]
    mx = dd.groupby('rowid').nclk.transform('max'); tt = dd[dd.nclk == mx]
    ntie = tt.groupby('rowid').item.transform('size'); tt = tt[ntie >= 2]
    rowu = {r.rowid: r for r in warm}
    ties = {}
    for rid, g in tt.groupby('rowid'):
        if rid not in rowu or r3.get(rid) != ship.at[rid, 'item']: continue     # rival switched: keep r3
        ties[rid] = g[['item', 'nclk', 'dsum', 'last_clk', 'f_pool']].values.tolist()
    print(f'  tie rows changeable {len(ties)} of warm {len(warm)}; 1-1 ties {sum(t[0][1]==1 for t in ties.values())}', flush=True)
    # ---- per-row features of each tied item from the user's own history < T
    feat = {}
    for rid, tl in ties.items():
        r = rowu[rid]; E = [e for e in ev[r.u] if e[0] < T]; items = [t[0] for t in tl]; F = {}
        for it, n, ds, lc, fp in tl:
            after = [e for e in E if e[0] > lc]
            skip = sum(1 for e in after if it in e[1] and e[2] != it)                 # shown, not clicked, since last click
            lost = sum(1 for e in after if it in e[1] and e[2] is not None and e[2] != it)
            oth = sum(1 for e in after if e[2] is not None and e[2] != it)            # clicks on anything else since
            othtie = sum(1 for e in after if e[2] in items and e[2] != it)            # clicks on another tied item since
            pcl = sum(1 for e in E if e[2] == it and e[0] >= R0)                      # clicks won on pooled slates
            shw = sum(1 for e in E if it in e[1]); fc = min(e[0] for e in E if e[2] == it)
            ash = sum(1 for e in after if it in e[1]); lsh = max([e[0] for e in E if it in e[1]] + [0])
            rsh5 = sum(1 for e in E[-5:] if it in e[1])
            slz = np.mean([len(e[1]) for e in E if e[2] == it])                       # mean slate size of its clicks
            F[it] = dict(skip=skip, lost=lost, oth=oth, othtie=othtie, pcl=pcl, ctr=n / max(shw, 1), shw=shw,
                         first=fc, slz=slz, gws=gws(it, r.u), gwr=gws(it, r.u, True), ds=ds, lc=lc, n=n, ash=ash, lsh=lsh, rsh5=rsh5)
        feat[rid] = F
    base = metrics('r3 policy', warm, r3)
    out = []
    def variant(name, key, cond=lambda F, tl: True):
        pk = dict(r3)
        for rid, F in feat.items():
            if not cond(F, ties[rid]): continue
            pk[rid] = max(F, key=lambda it: key(F[it]) + (F[it]['ds'], F[it]['lc']))
        metrics(name, warm, pk, base, out)
    is11 = lambda F, tl: tl[0][1] == 1; iskk = lambda F, tl: tl[0][1] >= 2
    variant('A fewest skips since', lambda f: (-f['skip'],))
    variant('A2 skips>=2 demote', lambda f: (-(f['skip'] >= 2),))
    variant('A3 fewest lost since', lambda f: (-f['lost'],))
    variant('B fewest oth-clicks', lambda f: (-f['oth'],))
    variant('B2 not moved-away', lambda f: (-(f['othtie'] > 0),))
    variant('C more pooled clicks', lambda f: (f['pcl'],))
    variant('C2 pooled kk only', lambda f: (f['pcl'],), iskk)
    variant('C3 pooled 11 only', lambda f: (f['pcl'],), is11)
    variant('D higher user ctr', lambda f: (round(f['ctr'], 6),))
    variant('E glob ws LOO', lambda f: (f['gws'],))
    variant('E2 glob ws last day', lambda f: (f['gwr'],))
    variant('F larger slate clicks', lambda f: (f['slz'],))
    variant('G newer first click', lambda f: (f['first'],))
    variant('G2 older first click kk', lambda f: (-f['first'],), iskk)
    both_exp = lambda F, tl: min(f['ash'] for f in F.values()) >= 1
    variant('H skip-rate both exposed', lambda f: (-f['skip'] / f['ash'] if f['ash'] else 0,), both_exp)
    variant('H2 skips>=2 demote, both exp', lambda f: (-(f['skip'] >= 2),), both_exp)
    def recent_alt(F, tl):   # every tied item appeared on one of the user's last 5 slates
        return min(f['rsh5'] for f in F.values()) >= 1
    variant('H3 fewest skips, all on last5', lambda f: (-f['skip'],), recent_alt)
    variant('Z reverse r3 (sanity)', lambda f: (-f['ds'], -f['lc']))
    res_all[Td] = out
    pd.to_pickle(dict(out=out), f'C:/ta/night-adarsh/phase2/loop/night-adarsh/r1/nami/res_T{Td}.pkl')
    print(f'  done T={Td} ({time.time()-t0:.0f}s)', flush=True)
