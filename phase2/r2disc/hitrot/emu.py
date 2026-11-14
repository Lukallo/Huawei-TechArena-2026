# Emulated round 2 (history = pre-round + round-1 events < T; x_pred = ALL round-1 rows >= T, scored on clicked ones).
# Baseline = mode 4 (bestresp 'model', own_prev) on warm rows, our round-1 offer (lane A) on rows mode 4 leaves empty.
# Policies from hits.apply_hits override the targeted rows. Scored: on-slate, LB, exact h2h, calibrated EST.
import sys, time, hashlib, collections, numpy as np, pandas as pd
import br4, hits
S = 'C:/Users/luka/AppData/Local/Temp/claude/aa3ac8f2a158dced/87e5f0f1-1cd6-4ef3-a3bb-0348b1bbf8d5/scratchpad/'
I = 'C:/Users/luka/Documents/Huawei/phase-2-round-1-input/'
R0 = 1736380800; DAY = 86400
CF = {1.0: 0.86, 2.0: 0.86, 3.0: 0.93, 4.0: 0.91}     # bestresp added-item calibration c (IDEAS.md of bestresp)
ev = pd.read_pickle(S + 'r2policy/ev.pkl')
cat = pd.read_csv(I + 'catalog.csv'); cv = dict(zip(cat.itemID, zip(cat.valid_from, cat.valid_to)))
valid = lambda it, ts: (lambda v: v is not None and v[0] <= ts < v[1])(cv.get(it))
half = lambda u: int(hashlib.md5(u.encode()).hexdigest(), 16) % 2
POL = [('one', dict(policy='one')), ('rot', dict(policy='rot')), ('gate', dict(policy='gate')), ('first2', dict(policy='firstk', k=2)), ('first3', dict(policy='firstk', k=3)),
       ('rot_q25', dict(policy='rot', qmin=0.25)), ('gate_new', dict(policy='gate', segments=('nohist',))), ('first2_one', dict(policy='firstk', k=2, segments=('one',))), ('gate_one', dict(policy='gate', segments=('one',))), ('rot_new', dict(policy='rot', segments=('nohist',))), ('one_new', dict(policy='one', segments=('nohist',)))]
res_all = {}
for Td in [float(x) for x in (sys.argv[1:] or ['4'])]:
    T = R0 + int(Td * DAY); t0 = time.time()
    fb = []; own = {}; xp = []; lab = {}
    for u, E in ev.items():
        for k, (ts, sl, c, r1, rowid, ours) in enumerate(E):
            if ts < T:
                eid = rowid or f'{u}_{k}'
                fb.append(dict(user_id=u, timestamp=ts, displayed_items=list(sl), clicked_item=c, event_id=eid))
                if ours: own[eid] = ours
            elif r1:
                xp.append((rowid, u, ts)); lab[rowid] = (set(sl), c, u, ours, ts)
    m4 = br4.pick(fb, cv, xp, mode='model', own_prev=own); P = dict(br4.LAST_P)
    base = {r: m4.get(r) or lab[r][3] for r, u, ts in xp}
    st = hits.hit_scores(fb); q, shown, clk, last, (fsh, fcl) = st
    print(f'T={Td} fb {len(fb)} xp {len(xp)} m4 rows {len(m4)} prep {time.time()-t0:.1f}s; hits',
          [(h[-6:], round(q[h], 3), fsh[h]) for h in sorted(q, key=lambda i: -q[i])])
    # segment per row (state frozen at T)
    def seg_of(u, ts):
        vc = [n for it, n in clk.get(u, {}).items() if valid(it, ts)]
        top = max(vc) if vc else 0
        return 'nohist' if top == 0 else ('one' if top == 1 else 'warm')
    rows = sorted(xp, key=lambda x: (x[1], x[2]))
    seg = {r: seg_of(u, ts) for r, u, ts in rows}
    newu = {r: (u not in shown) for r, u, ts in rows}
    # calibration: hit win rate on clicked slates where a hit is on the real slate, by (kind, real prior displays)
    allh = set(hits.hit_scores(fb, qmin=0.0)[0]) & set(q)
    cal_rows = []
    for u, E in ev.items():
        cnt = collections.Counter()
        for (ts, sl, c, r1, rowid, ours) in E:
            if ts >= T and r1 and c is not None:
                for h in q:
                    if h in sl and clk.get(u, {}).get(h, 0) == 0: cal_rows.append((half(u), seg_of(u, ts), h, min(cnt[h], 3), int(c == h), u))
            for it in sl: cnt[it] += 1
    cal = pd.DataFrame(cal_rows, columns=['half', 'kind', 'h', 'm', 'y', 'u'])
    cal['kind2'] = cal.kind.where(cal.kind != 'warm', 'warm')
    tab = cal.groupby(['half', 'kind', 'm']).y.agg(['sum', 'count'])
    print(' hit-on-slate win rate by kind x prior displays (both halves):')
    print(cal.groupby(['kind', 'm']).y.agg(['mean', 'count']).round(3).unstack('m').to_string())
    print(' by hit x prior displays (segment rows):')
    print(cal[cal.kind != 'warm'].groupby(['h', 'm']).y.agg(['mean', 'count']).round(3).unstack('m').to_string())
    def calv(hv, kind, m):   # other half's rate, shrunk to the pooled kind rate
        oh = 1 - hv; kk = kind if kind != 'warm' else 'one'
        s, n = (tab.loc[(oh, kk, m)].values if (oh, kk, m) in tab.index else (0, 0))
        pk = cal[(cal.half == oh) & (cal.kind == kk)].y.mean()
        return (s + 10 * pk) / (n + 10)
    # policies
    out = []
    pols = {'mode4': base}
    for name, kw in POL:
        kw = dict(kw); qmin = kw.pop('qmin', None)
        stt = st if qmin is None else hits.hit_scores(fb, qmin=qmin)
        pols[name] = hits.apply_hits(base, fb, cv, xp, state=stt, **kw)
    for name, pk in pols.items():
        cnt = {}; prev_u = None
        for r, u, ts in rows:
            if u != prev_u: prev_u = u; cnt = collections.Counter(shown.get(u, {}))
            sl, c, _, ours, _ = lab[r]; it = pk[r]
            if c is not None and seg[r] != 'warm':
                on = it in sl; y = int(it == c)
                if on: est = y
                elif it in q and clk.get(u, {}).get(it, 0) == 0: est = calv(half(u), seg[r], min(cnt[it], 3))
                else: est = CF[Td] * P.get((r, it), 0.0)
                out.append((Td, name, r, u, half(u), seg[r], newu[r], it, int(on), y, est, it in q, min(cnt[it], 3) if it in q else -1, P.get((r, it), np.nan), it == ours, calv(half(u), seg[r], min(cnt[it], 3)) if it in q else np.nan, clk.get(u, {}).get(it, 0)))
            for h in q:
                if h in sl or h == it: cnt[h] += 1
    d = pd.DataFrame(out, columns=['T', 'pol', 'rowid', 'u', 'half', 'seg', 'new', 'item', 'on', 'y', 'est', 'ishit', 'm', 'p', 'isours', 'hcal', 'uclk'])
    nclk_all = sum(1 for r in lab if lab[r][1] is not None)
    res_all[Td] = (d, nclk_all, cal)
    print(f' clicked rows all {nclk_all}; segment clicked rows', d[d.pol == 'mode4'].seg.value_counts().to_dict(), f'time {time.time()-t0:.1f}s')
pd.to_pickle(res_all, 'emu_res.pkl')
