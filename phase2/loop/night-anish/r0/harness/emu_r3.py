# Round-2 emulation on round-1 data: feedback = pre-round + round-1 events < day T; test = clicked round-1 rows >= T.
# Policies: anchor (shipped rule) and round-3 policy (bestresp rival 0.7, tie_decay 0.95, own_prev = our r1 offers).
# usage: python emu_r3.py 4 3      -> prints metrics, writes rows_T{T}.pkl (per-row table for the error map)
import sys, time, collections, numpy as np, pandas as pd
sys.path.insert(0, '/tmp/claude-0/-home-user-Huawei-TechArena-2026/df415ef6-6351-5860-b11f-f13f5ec17ca9/scratchpad/night-anish/phase2/loop/night-anish/r0/harness')
import bestresp_r3 as br
H = '/tmp/claude-0/-home-user-Huawei-TechArena-2026/df415ef6-6351-5860-b11f-f13f5ec17ca9/scratchpad/night-anish/phase2/loop/night-anish/r0/harness/'
R0 = 1736380800; DAY = 86400; B = 300
ev = pd.read_pickle(H + 'ev.pkl')
cat = pd.read_parquet('/tmp/claude-0/-home-user-Huawei-TechArena-2026/df415ef6-6351-5860-b11f-f13f5ec17ca9/scratchpad/data/r1in/catalog.parquet', columns=['itemID', 'valid_from', 'valid_to'])
cv = dict(zip(cat.itemID, zip(cat.valid_from, cat.valid_to)))
valid = lambda it, ts: (lambda v: v is not None and v[0] <= ts < v[1])(cv.get(it))
R3 = dict(mode='rival', rival_thr=0.7, tie_decay=0.95, tie_consensus=0.0)

def boot(users, a, b=None, seed=0):
    """user bootstrap SE (x100) of mean(a) or mean(a-b)."""
    rng = np.random.default_rng(seed); x = a.astype(float) - (0 if b is None else b.astype(float))
    g = pd.DataFrame(dict(u=users, x=x)).groupby('u').x.agg(['sum', 'size']).values
    bs = [(lambda s: s[0] / s[1])(g[rng.integers(0, len(g), len(g))].sum(0)) for _ in range(B)]
    return np.std(bs) * 100

def metrics(name, rows, pk, base=None):
    it = np.array([pk.get(r.rowid) for r in rows], dtype=object)
    on = np.array([i in r.slate for i, r in zip(it, rows)]); won = np.array([i == r.click for i, r in zip(it, rows)])
    U = np.array([r.u for r in rows])
    s = f'  {name:14s} rows {len(rows)} onslate {on.mean()*100:.2f} os_score {won.sum()/max(on.sum(),1)*100:.2f} LB {won.mean()*100:.2f} (SE {boot(U, won):.2f})'
    if base is not None:
        bw = base[1]; s += f' | dLB {(won.mean()-bw.mean())*100:+.2f} (SE {boot(U, won, bw):.2f}) differ {np.mean(it != base[0])*100:.1f}%'
        both = on & base[2] & (it != base[0]); s += f' h2h n={both.sum()} d {(won[both].mean()-bw[both].mean())*100 if both.sum() else 0:+.1f}'
    print(s, flush=True); return it, won, on

for Td in [float(a) for a in sys.argv[1:]] or [4.0]:
    T = R0 + int(Td * DAY); t0 = time.time()
    fb = []; own = {}; test = []
    Row = collections.namedtuple('Row', 'rowid u ts slate click')
    for u, E in ev.items():
        for k, (ts, sl, c, r1, rowid, ours) in enumerate(E):
            if ts < T:
                eid = rowid or f'{u}_{k}'
                fb.append(dict(user_id=u, timestamp=ts, displayed_items=list(sl), clicked_item=c, event_id=eid))
                if ours: own[eid] = ours
            elif r1 and c is not None:
                test.append(Row(rowid, u, ts, frozenset(sl), c))
    xp = [(r.rowid, r.u, r.ts) for r in test]
    anc = br.pick(fb, cv, xp, mode='shipped')
    r3 = br.pick(fb, cv, xp, own_prev=own, **R3); d3 = br.LAST['d'].copy()
    r3t = br.pick(fb, cv, xp, own_prev=own, mode='shipped', tie_decay=0.95)   # r3 default pick (no rival switch)
    warm = [r for r in test if r.rowid in anc]
    print(f'T={Td}: all clicked test rows {len(test)}, warm {len(warm)}  ({time.time()-t0:.0f}s)')
    # independent re-implementation of the anchor rule
    mine = {}; st = {}
    for u, E in ev.items():
        cnt = collections.Counter(); last = {}
        for (ts, sl, c, r1, rowid, ours) in E:
            if ts >= T: break
            if c: cnt[c] += 1; last[c] = ts
        st[u] = (cnt, last)
    for r in test:
        cnt, last = st[r.u]; vv = [i for i in cnt if valid(i, r.ts)]
        if vv: mine[r.rowid] = max(vv, key=lambda i: (cnt[i], last[i]))
    print(f'  own re-impl anchor agrees on {np.mean([mine.get(r.rowid) == anc[r.rowid] for r in warm])*100:.2f}% of warm rows, covers {sum(r.rowid in mine for r in test)}')
    a = metrics('anchor', warm, anc)
    metrics('r3 policy', warm, r3, a); metrics('r3 tie-only', warm, r3t, a)
    # null 1: two independent random tie-breaks among tied-top valid past clicks, compared with each other (expect ~0)
    def rtie(seed):
        rng = np.random.default_rng(seed); out = {}
        for r in warm:
            cnt, last = st[r.u]; vv = [i for i in cnt if valid(i, r.ts)]; m = max(cnt[i] for i in vv)
            top = sorted(i for i in vv if cnt[i] == m); out[r.rowid] = top[rng.integers(len(top))]
        return out
    ra = metrics('rand-tie A', warm, rtie(11), a)
    metrics('rand-tie B-A', warm, rtie(22), ra)
    # null 2: placebo - random per-user sign flip of the r3-anchor difference, 200 draws (expect mean 0, sd ~ SE)
    it3 = np.array([r3.get(r.rowid) for r in warm], dtype=object); w3 = np.array([i == r.click for i, r in zip(it3, warm)])
    U = np.array([r.u for r in warm]); uu = sorted(set(U)); x = w3.astype(float) - a[1]
    g = pd.DataFrame(dict(u=U, x=x)).groupby('u').x.sum().reindex(uu).values; rg = np.random.default_rng(5)
    pl = [(rg.choice([-1, 1], len(uu)) * g).sum() / len(U) * 100 for _ in range(200)]
    print(f'  null sign-flip placebo dLB mean {np.mean(pl):+.3f} sd {np.std(pl):.2f} (200 draws)')
    # per-row table for the error map
    dr = d3.set_index(['rowid', 'item'])
    rec = []
    for r in test:
        cnt, last = st[r.u]; vv = [i for i in cnt if valid(i, r.ts)]
        m = max([cnt[i] for i in vv] + [0]); ntop = sum(cnt[i] == m for i in vv) if vv else 0
        nh = sum(1 for e in ev[r.u] if e[0] < T); nhc = sum(cnt.values())
        p3 = r3.get(r.rowid); fpool = dr.f_pool.get((r.rowid, p3), np.nan) if p3 else np.nan
        pp = dr.p.get((r.rowid, p3), np.nan) if p3 else np.nan
        rec.append((r.rowid, r.u, r.ts, r.click, r.slate, anc.get(r.rowid), p3, r3t.get(r.rowid), len(vv), m, ntop, nh, nhc, fpool, pp,
                    cv[p3][1] if p3 in cv else np.nan))
    df = pd.DataFrame(rec, columns='rowid u ts click slate anc r3 r3t n_valid topcnt ntop n_hist n_hclk fpool_r3 p_r3 vt_r3'.split())
    df['T'] = Td; df.to_pickle(H + f'rows_T{Td}.pkl'); print(f'  wrote rows_T{Td}.pkl ({time.time()-t0:.0f}s)', flush=True)
