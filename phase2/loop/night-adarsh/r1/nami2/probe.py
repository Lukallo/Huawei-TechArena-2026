# Nami2 r1b: fallback item for rows WITH history but NO valid past click.
# usage: python probe.py 0 1 2 3   (history strictly before R0 + T days; test = clicked round-1 rows >= T)
# Segments: nev = history, never clicked; exp = clicks, all expired at the row's time (natural);
#           sim = warm users with their past-click items masked (treated as expired) -- a PROXY.
# Baseline = our realised round-1 offer on that row (lane A proxy; the lane A model is not available locally).
import sys, time, collections, pickle, numpy as np, pandas as pd
H = 'C:/ta/night-adarsh/phase2/loop/night-adarsh/r0/robin/'
O = 'C:/ta/night-adarsh/phase2/loop/night-adarsh/r1/nami2/'
R0 = 1736380800; DAY = 86400; B = 300
ev = pd.read_pickle(H + 'ev.pkl')
cat = pd.read_parquet('C:/ta/data/r1in/catalog.parquet', columns=['itemID', 'valid_from', 'valid_to'])
cv = dict(zip(cat.itemID, zip(cat.valid_from, cat.valid_to)))
valid = lambda it, ts: (lambda v: v is not None and v[0] <= ts < v[1])(cv.get(it))


def boot(users, x, seed=0):
    rng = np.random.default_rng(seed)
    g = pd.DataFrame(dict(u=users, x=x.astype(float))).groupby('u').x.agg(['sum', 'size']).values
    return np.std([(lambda s: s[0] / s[1])(g[rng.integers(0, len(g), len(g))].sum(0)) for _ in range(B)]) * 100


def argmax(items, key):
    best, bk = None, None
    for i in items:
        k = key(i)
        if bk is None or k > bk: best, bk = i, k
    return best


Row = collections.namedtuple('Row', 'rowid u ts slate click ours seg')
allres = []
for Td in [float(a) for a in sys.argv[1:]] or [3.0]:
    T = R0 + int(Td * DAY); t0 = time.time()
    clk = collections.defaultdict(list)          # user -> [(item, ts)]
    shown = collections.defaultdict(collections.Counter)   # user -> item -> times on slate (excl our own offer)
    shownA = collections.defaultdict(collections.Counter)  # user -> item -> times on slate (incl our own offer)
    pop6 = collections.Counter()
    nsl = collections.Counter(); nhist = collections.Counter()
    pop1 = collections.Counter(); popA = collections.Counter(); sh1 = collections.Counter(); shA = collections.Counter()
    item_users = collections.defaultdict(set)
    test = []
    for u, E in ev.items():
        for (ts, sl, c, r1, rowid, ours) in E:
            if ts < T:
                nhist[u] += 1; nsl[u] += 1
                for i in sl:
                    shownA[u][i] += 1
                    if i != ours: shown[u][i] += 1
                    shA[i] += 1
                    if ts >= T - DAY: sh1[i] += 1
                if c:
                    clk[u].append((c, ts)); popA[c] += 1; item_users[c].add(u)
                    if ts >= T - DAY: pop1[c] += 1
                    if ts >= T - DAY // 4: pop6[c] += 1
            elif r1 and c is not None:
                test.append((rowid, u, ts, frozenset(sl), c, ours))
    # successor: for users who clicked e, what they clicked after their last click on e (history only)
    succ_cache = {}
    def succ(e):
        if e not in succ_cache:
            cnt = collections.Counter()
            for v in item_users[e]:
                last = max(t for i, t in clk[v] if i == e)
                for i, t in clk[v]:
                    if t > last and i != e: cnt[i] += 1
            succ_cache[e] = cnt
        return succ_cache[e]
    co_cache = {}
    def co(u, items):
        key = (u, items)
        if key not in co_cache:
            cnt = collections.Counter(); w = collections.Counter(i for i, _ in clk[u])
            for e in set(items):
                for v in item_users[e]:
                    if v == u: continue
                    for j in {i for i, _ in clk[v]}:
                        cnt[j] += w[e]
            co_cache[key] = cnt
        return co_cache[key]
    top = lambda C, k=300: [i for i, _ in C.most_common(k)]
    gl_items = list(dict.fromkeys(top(popA) + top(pop1) + top(sh1) + top(shA)))   # candidate pool (+ user-specific below)
    rows = []
    for rowid, u, ts, sl, c, ours in test:
        if nhist[u] == 0: continue
        ci = [i for i, _ in clk[u]]
        if not ci: seg = 'nev'
        elif not any(valid(i, ts) for i in ci): seg = 'exp'
        else: seg = 'sim'
        rows.append(Row(rowid, u, ts, sl, c, ours, seg))
    print(f'T={Td}: test rows with history {len(rows)} ' + str(collections.Counter(r.seg for r in rows)) + f' ({time.time()-t0:.0f}s)', flush=True)
    wr = lambda j: (popA[j] + 1) / (shA[j] + 20)                   # pooled win share on slates (smoothed)
    P = collections.defaultdict(dict)
    for r in rows:
        mine = {i for i, _ in clk[r.u]}
        su = shown[r.u]; n = max(nsl[r.u], 1)
        extra = list(su)
        if r.seg != 'nev':
            items = tuple(sorted(mine)); cc = co(r.u, items)
            sc = collections.Counter()
            for e in mine: sc.update(succ(e))
            extra += top(cc, 200) + top(sc, 200)
        cand = [j for j in dict.fromkeys(gl_items + extra) if j not in mine and valid(j, r.ts)]
        if not cand: continue
        hit = argmax(cand, lambda j: (pop1[j], popA[j]))
        P['hit1d'][r.rowid] = hit
        P['hitAll'][r.rowid] = argmax(cand, lambda j: (popA[j], pop1[j]))
        P['hitWR'][r.rowid] = argmax([j for j in cand if shA[j] >= 50] or cand, lambda j: (wr(j), pop1[j]))
        ns = [j for j in cand if su[j] == 0]
        P['hit_unseen'][r.rowid] = argmax(ns, lambda j: (pop1[j], popA[j])) if ns else hit
        sa = shownA[r.u]; nsa = [j for j in cand if sa[j] == 0]
        P['hit_unseenA'][r.rowid] = argmax(nsa, lambda j: (pop1[j], popA[j])) if nsa else hit
        for k in (1, 2, 4):     # alt_hits-like: user shown the hit >= k times without a click -> best hit not shown
            P[f'hit2_if_seen{k}'][r.rowid] = (argmax(nsa, lambda j: (pop1[j], popA[j])) if nsa else hit) if sa[hit] >= k else hit
            ord2 = sorted(cand, key=lambda j: (pop1[j], popA[j]), reverse=True)[:5]
            nxt = [j for j in ord2 if sa[j] < k]
            P[f'nexthit_if_seen{k}'][r.rowid] = nxt[0] if nxt else hit
        P['hit6h'][r.rowid] = argmax(cand, lambda j: (pop6[j], pop1[j]))
        P['ctr1d'][r.rowid] = argmax([j for j in cand if sh1[j] >= 200] or cand, lambda j: ((pop1[j] + 1) / (sh1[j] + 20), pop1[j]))
        P['hit_x_onslate'][r.rowid] = argmax(cand, lambda j: (pop1[j] * (su[j] + 1) / (n + 1), popA[j]))
        P['glob_onslate1d'][r.rowid] = argmax(cand, lambda j: (sh1[j], pop1[j]))
        P['riv_u'][r.rowid] = argmax(cand, lambda j: (su[j], pop1[j]))          # most shown to the user (dead-pick control)
        P['riv_u_x_wr'][r.rowid] = argmax(cand, lambda j: (su[j] / n * wr(j), pop1[j]))
        P['riv_u_x_pop'][r.rowid] = argmax(cand, lambda j: ((su[j] + 0.5) / (n + 1) * (pop1[j] + 1), popA[j]))
        P['hit_if_shown'][r.rowid] = argmax([j for j in cand if su[j] > 0] or cand, lambda j: (pop1[j], popA[j]))
        if r.seg != 'nev':
            P['co_click'][r.rowid] = argmax(cand, lambda j: (cc[j], pop1[j])) if any(cc[j] for j in cand) else hit
            P['co_click_norm'][r.rowid] = argmax(cand, lambda j: (cc[j] / (len(item_users[j]) + 5) ** 0.5, pop1[j])) if any(cc[j] for j in cand) else hit
            P['successor'][r.rowid] = argmax(cand, lambda j: (sc[j], pop1[j])) if any(sc[j] for j in cand) else hit
            P['co_x_riv'][r.rowid] = argmax(cand, lambda j: ((cc[j] + 1) * (su[j] + 0.5) * (pop1[j] + 1), popA[j]))
    # evaluation
    df = pd.DataFrame(rows)
    df['hit'] = [P['hit1d'].get(x, o) for x, o in zip(df.rowid, df.ours)]
    df['mine'] = [{i for i, _ in clk[u]} for u in df.u]
    df['cl_out'] = [c not in m for c, m in zip(df.click, df.mine)]
    print(f'  r1 offer == hit1d on nev {np.mean((df.ours == df.hit)[df.seg == "nev"])*100:.1f}% exp {np.mean((df.ours == df.hit)[df.seg == "exp"])*100:.1f}% sim {np.mean((df.ours == df.hit)[df.seg == "sim"])*100:.1f}%; sim click outside past clicks {df.cl_out[df.seg == "sim"].mean()*100:.1f}%')
    df.loc[df.seg == 'sim', 'ours'] = df.loc[df.seg == 'sim', 'hit']   # sim baseline = the day hit (lane A proxy)
    df['seg2'] = np.where((df.seg == 'sim') & df.cl_out, 'sim_out', df.seg)
    base_won = (df.ours == df.click).values
    for seg in ['nev', 'exp', 'sim', 'sim_out']:
        m = ((df.seg == seg) | (df.seg2 == seg)).values
        if m.sum() == 0: continue
        d = df[m]; U = d.u.values; bw = base_won[m]
        day = (d.ts - R0) // DAY
        ceil = d.groupby(day).click.agg(lambda c: c.value_counts().iloc[0]).sum() / len(d) * 100
        print(f'  [{seg}] rows {len(d)} users {d.u.nunique()} base(r1 offer) LB {bw.mean()*100:.2f} (SE {boot(U, bw):.2f}) '
              f'best item/day hindsight {ceil:.2f}', flush=True)
        for name in P:
            it = np.array([P[name].get(x, r.ours) for x, r in zip(d.rowid, d.itertuples())], dtype=object)
            on = np.array([i in s for i, s in zip(it, d.slate)]); won = (it == d.click.values)
            diff = (won.astype(float) - bw); se = boot(U, diff)
            ch = (it != d.ours.values); both = ch & on
            h = (won[both].mean() - bw[both].mean()) * 100 if both.sum() else np.nan
            print(f'    {name:15s} onslate {on.mean()*100:5.1f} LB {won.mean()*100:5.2f} dLB {diff.mean()*100:+6.2f} (SE {se:.2f}) '
                  f'z {diff.mean()*100/max(se,1e-9):+.2f} changed {ch.mean()*100:4.1f}% h2h n={both.sum()} d {h:+.1f}', flush=True)
            allres.append(dict(T=Td, seg=seg, policy=name, rows=len(d), users=d.u.nunique(), base=bw.mean()*100,
                               LB=won.mean()*100, dLB=diff.mean()*100, se=se, onslate=on.mean()*100, changed=ch.mean()*100,
                               h2h_n=int(both.sum()), h2h=h, ceil=ceil))
    print(f'  done T={Td} ({time.time()-t0:.0f}s)', flush=True)
pd.DataFrame(allres).to_csv(O + 'res_' + '_'.join(sys.argv[1:]) + '.csv', index=False)
