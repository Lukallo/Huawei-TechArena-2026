# Error map for the round-3 policy. Uses rows_T{T}.pkl from emu_r3.py, ev.pkl, round-1 labels (cold rows), r2in (shares).
# usage: python errmap.py   -> prints tables, writes errmap_tables.pkl, rows_seg_T*.pkl, rows_r1_T0.pkl, rows_r2in.pkl
import sys, gzip, json, collections, numpy as np, pandas as pd
sys.path.insert(0, '/tmp/claude-0/-home-user-Huawei-TechArena-2026/df415ef6-6351-5860-b11f-f13f5ec17ca9/scratchpad/night-anish/phase2/loop/night-anish/r0/harness')
import bestresp_r3 as br
H = '/tmp/claude-0/-home-user-Huawei-TechArena-2026/df415ef6-6351-5860-b11f-f13f5ec17ca9/scratchpad/night-anish/phase2/loop/night-anish/r0/harness/'; R0 = 1736380800; DAY = 86400
ev = pd.read_pickle(H + 'ev.pkl')
cat = pd.read_parquet('/tmp/claude-0/-home-user-Huawei-TechArena-2026/df415ef6-6351-5860-b11f-f13f5ec17ca9/scratchpad/data/r1in/catalog.parquet', columns=['itemID', 'valid_from', 'valid_to'])
cv = dict(zip(cat.itemID, zip(cat.valid_from, cat.valid_to)))
valid = lambda it, ts: (lambda v: v is not None and v[0] <= ts < v[1])(cv.get(it))
ours1 = {e[4]: e[5] for E in ev.values() for e in E if e[3]}
rng = np.random.default_rng(1)


def se_u(users, x, B=300):
    g = pd.DataFrame(dict(u=users, x=x.astype(float))).groupby('u').x.agg(['sum', 'size']).values
    return np.std([(lambda s: s[0] / s[1])(g[rng.integers(0, len(g), len(g))].sum(0)) for _ in range(B)]) * 100


WS = [0, 0.5, 1, 2, 1000]


def loo_ceiling(d, T):
    """hindsight taste ceiling: item valid at ts maximising hist_count + w * (user's clicks in OTHER clicked round rows >= T),
    tie -> most recent click; one column per w (w=0 is the anchor rule). Ceiling of a segment = best w on that segment."""
    out = []
    for u, g in d.groupby('u'):
        hc = collections.Counter(); hl = {}
        for e in ev[u]:
            if e[0] < T and e[2]: hc[e[2]] += 1; hl[e[2]] = e[0]
        rc = collections.Counter(g.click); rts = collections.defaultdict(list)
        for c, t in zip(g.click, g.ts): rts[c].append(t)
        for r in g.itertuples():
            cnt = rc.copy(); cnt[r.click] -= 1
            items = [i for i in set(hc) | {i for i in cnt if cnt[i] > 0} if valid(i, r.ts)]
            res = [r.rowid, r.click in hc and valid(r.click, r.ts)]
            for w in WS:
                if not items: res.append(False); continue
                lt = lambda i: max([hl.get(i, 0)] + [t for t in rts.get(i, []) if t != r.ts and t < r.ts])
                best = max(items, key=lambda i: (hc.get(i, 0) + w * cnt.get(i, 0), lt(i)))
                res.append(best == r.click)
            out.append(res)
    o = pd.DataFrame(out, columns=['rowid', 'c_orc'] + [f'c_w{w}' for w in WS]).set_index('rowid')
    d = d.join(o, on='rowid')
    return d


def item_ceiling(d, segcol):
    """best single item per (segment, UTC day) in hindsight: feasible-class ceiling for rows without usable history."""
    day = (d.ts - R0) // DAY
    best = d.groupby([d[segcol], day]).click.agg(lambda c: c.value_counts().iloc[0])
    return (best.groupby(level=0).sum() / d.groupby(segcol).size() * 100).to_dict()


def seg_warm(d):
    return np.where(d.n_hist == 0, 'cold (no history)',
           np.where(d.n_hclk == 0, 'history, never clicked',
           np.where(d.n_valid == 0, 'history, clicks all expired',
           np.where(d.n_hclk == 1, 'warm 1-click user',
           np.where(d.ntop >= 2, 'warm tied top count', 'warm clear favourite')))))


NOHIST = ('cold (no history)', 'history, never clicked', 'history, clicks all expired', 'no r3 pick')


def table(d, segcol, label, total):
    rows = []; ci = item_ceiling(d, segcol)
    for s, g in d.groupby(segcol):
        n = len(g); ours = g.won.mean() * 100
        cl = max(g[f'c_w{w}'].mean() for w in WS) * 100 if 'c_w0' in g else g.c_loo.mean() * 100
        bw = max(WS, key=lambda w: g[f'c_w{w}'].mean()) if 'c_w0' in g else 'inround'
        c = ci[s] if s in NOHIST else cl
        c = max(c, ours)
        rows.append(dict(frame=label, dim=segcol, segment=s, rows=n, share=n / total * 100, onslate=g.on.mean() * 100, ours=ours,
                         se=se_u(g.u.values, g.won.values) if g.u.nunique() > 1 else np.nan, ceil_taste=cl, best_w=bw,
                         ceil_item=ci[s], ceil=c, ceil_oracle=g.c_orc.astype(float).mean() * 100, lost=n / total * (c - ours)))
    return rows


def prep(T):
    d = pd.read_pickle(H + f'rows_T{T}.pkl'); Tt = R0 + int(T * DAY)
    d['pick'] = d.r3.where(d.r3.notna(), d.rowid.map(ours1))   # no warm pick -> lane A; proxy = our realised round-1 offer
    d['on'] = [p in s for p, s in zip(d.pick, d.slate)]; d['won'] = d.pick == d.click
    d = loo_ceiling(d, Tt); d['seg'] = seg_warm(d)
    d['stale'] = 'stale ' + ((d.ts - Tt) // DAY).astype(int).astype(str) + 'd'
    left = (d.vt_r3 - d.ts) / DAY
    d['vt'] = np.where(d.r3.isna(), 'no r3 pick', np.where(left < 1, 'pick expires <1d', np.where(left < 3, 'pick expires 1-3d', 'pick expires >=3d')))
    d['riv'] = np.where(d.r3.isna(), 'no r3 pick', np.where(d.fpool_r3 > 0.5, 'rivals agree (f>0.5)',
               np.where(d.fpool_r3 > 0, 'rivals sometimes (0<f<=0.5)', 'rivals never offered our pick')))
    d['sw'] = np.where(d.r3.isna(), 'no r3 pick', np.where(d.r3 == d.anc, 'r3 = anchor', 'r3 != anchor'))
    return d


allrows = []
for T in [1.0, 3.0]:
    d = prep(T); n = len(d); lab = f'emu T={int(T)}'
    for col in ['seg', 'stale', 'vt', 'riv', 'sw']:
        allrows += table(d, col, lab, n)
    print(lab, 'clicked rows', n, 'r3 LB(all clicked) %.2f' % (d.won.mean() * 100),
          'taste ceilings by w', {w: round(d[f'c_w{w}'].mean() * 100, 2) for w in WS}, 'oracle %.2f' % (d.c_orc.astype(float).mean() * 100), flush=True)
    d.to_pickle(H + f'rows_seg_T{T}.pkl')

# ---- round-1 realised, T=0 frame (history = pre-round only): cold and expired rows; ours = our realised round-1 offer
recs = []
for u, E in ev.items():
    hc = collections.Counter(); nh = 0
    for e in E:
        if not e[3]:
            nh += 1
            if e[2]: hc[e[2]] += 1
    for e in E:
        if e[3] and e[2]:
            vv = [i for i in hc if valid(i, e[0])]
            recs.append((e[4], u, e[0], e[2], frozenset(e[1]), e[5], nh, sum(hc.values()), len(vv)))
r1 = pd.DataFrame(recs, columns='rowid u ts click slate ours n_hist n_hclk n_valid'.split())
r1['won'] = r1.ours == r1.click; r1['on'] = True
r1['day'] = ((r1.ts - R0) // DAY).astype(int)
r1['seg'] = np.where(r1.n_hist == 0, 'cold (no history)', np.where(r1.n_hclk == 0, 'history, never clicked',
            np.where(r1.n_valid == 0, 'history, clicks all expired', 'warm (r1 policy, not r3)')))
out = []
for u, g in r1.groupby('u'):
    rc = collections.Counter(g.click); rl = dict(zip(g.click, g.ts))
    for r in g.itertuples():
        cnt = rc.copy(); cnt[r.click] -= 1
        items = [i for i in cnt if cnt[i] > 0 and valid(i, r.ts)]
        out.append(bool(items) and max(items, key=lambda i: (cnt[i], rl[i])) == r.click)
r1['c_loo'] = out; r1['c_orc'] = np.nan; r1['c_item'] = np.nan
for s in ['cold (no history)', 'history, never clicked', 'history, clicks all expired']:
    m = r1.seg == s; best = 0
    for dday, g in r1[m].groupby('day'):
        best += g.click.value_counts().iloc[0]
    print(f'r1 T=0 {s}: rows {m.sum()} ours {r1.won[m].mean()*100:.2f} best single item/day {best/max(m.sum(),1)*100:.2f} '
          f'in-round LOO {r1.c_loo[m].mean()*100:.2f}', flush=True)
    r1.loc[m, 'c_item'] = best / max(m.sum(), 1)
allrows += table(r1, 'seg', 'r1 realised T=0', len(r1))
r1.to_pickle(H + 'rows_r1_T0.pkl')
tab = pd.DataFrame(allrows)

# ---- real round-2 input shares (rows, no labels): history = r2in feedback, pick = r3 policy on r2in
fb = [json.loads(l) for l in open('/tmp/claude-0/-home-user-Huawei-TechArena-2026/df415ef6-6351-5860-b11f-f13f5ec17ca9/scratchpad/data/r2in/feedback.jsonl', 'rt')]
cat2 = pd.read_parquet('/tmp/claude-0/-home-user-Huawei-TechArena-2026/df415ef6-6351-5860-b11f-f13f5ec17ca9/scratchpad/data/r2in/catalog.parquet', columns=['itemID', 'valid_from', 'valid_to'])
cv2 = dict(zip(cat2.itemID, zip(cat2.valid_from, cat2.valid_to)))
v2 = lambda it, ts: (lambda v: v is not None and v[0] <= ts < v[1])(cv2.get(it))
own = json.load(open('/tmp/claude-0/-home-user-Huawei-TechArena-2026/df415ef6-6351-5860-b11f-f13f5ec17ca9/scratchpad/night-anish/venue/solution/own_prev.json'))
x2 = pd.read_parquet('/tmp/claude-0/-home-user-Huawei-TechArena-2026/df415ef6-6351-5860-b11f-f13f5ec17ca9/scratchpad/data/r2in/x_pred.parquet'); W0 = json.load(open('/tmp/claude-0/-home-user-Huawei-TechArena-2026/df415ef6-6351-5860-b11f-f13f5ec17ca9/scratchpad/data/r2in/round_config.json'))['window'][0]
pk = br.pick(fb, cv2, x2[['rowid', 'user_id', 'timestamp']].itertuples(index=False, name=None), own_prev=own,
             mode='rival', rival_thr=0.7, tie_decay=0.95, tie_consensus=0.0)
dd = br.LAST['d'].set_index(['rowid', 'item'])
hist = collections.defaultdict(list)
for e in fb: hist[e['user_id']].append(e)
rec = []
for r in x2.itertuples():
    E = hist.get(r.user_id, []); hc = collections.Counter(e['clicked_item'] for e in E if e.get('clicked_item'))
    vv = [i for i in hc if v2(i, r.timestamp)]; m = max([hc[i] for i in vv] + [0]); ntop = sum(hc[i] == m for i in vv)
    p = pk.get(r.rowid); f = dd.f_pool.get((r.rowid, p), np.nan) if p else np.nan
    rec.append((r.rowid, len(E), sum(hc.values()), len(vv), ntop, p, f, cv2[p][1] - r.timestamp if p in cv2 else np.nan,
                (r.timestamp - W0) // DAY))
r2 = pd.DataFrame(rec, columns='rowid n_hist n_hclk n_valid ntop pick fpool left day'.split())
r2['seg'] = seg_warm(r2)
r2['stale'] = 'stale ' + r2.day.astype(int).astype(str) + 'd'
r2['vt'] = np.where(r2.pick.isna(), 'no r3 pick', np.where(r2.left < DAY, 'pick expires <1d', np.where(r2.left < 3 * DAY, 'pick expires 1-3d', 'pick expires >=3d')))
r2['riv'] = np.where(r2.pick.isna(), 'no r3 pick', np.where(r2.fpool > 0.5, 'rivals agree (f>0.5)',
            np.where(r2.fpool > 0, 'rivals sometimes (0<f<=0.5)', 'rivals never offered our pick')))
sh2 = {}
for col in ['seg', 'stale', 'vt', 'riv']:
    for k, v in (r2[col].value_counts(normalize=True) * 100).items():
        sh2[(col, k)] = v
r2.to_pickle(H + 'rows_r2in.pkl')
tab['r2_share'] = [sh2.get((dm, s), np.nan) for dm, s in zip(tab.dim, tab.segment)]
tab['lost_r2w'] = tab.r2_share / 100 * (tab.ceil - tab.ours)
tab.to_pickle(H + 'errmap_tables.pkl')
pd.set_option('display.width', 250); pd.set_option('display.max_rows', 200)
print(tab.round(2).to_string())
print('r2 x_pred rows', len(r2), 'r3 warm picks', r2.pick.notna().sum())
