

# ----------------------------------------------------------------------------------------------- decision (drop-in pick)
POOLED_FROM = 1736380800      # round-1 start: events from here on are pooled multi-team slates
ALPHA, DELTA, L2 = 1.0, 0.10, 1.0
FEATS = __FEATS__
LAGS = __LAGS__


def _events(feedback_events, own_prev=None):
    ev = collections.defaultdict(list)
    for e in feedback_events:
        ts = int(e['timestamp']); c = e.get('clicked_item') or None
        ours = own_prev.get(e.get('event_id')) if own_prev else None
        ev[e['user_id']].append((ts, tuple(e['displayed_items']), c, int(ts >= POOLED_FROM), None, ours))
    for u in ev: ev[u].sort(key=lambda x: x[0])
    return ev


def pick(feedback_events, catalog_validity, x_pred_rows, mode='model', warm_only=True, alpha=ALPHA, delta=DELTA,
         own_prev=None, verbose=False, feats=None, lags=None, l2=L2):
    t0 = time.time(); feats = feats or FEATS; lags = LAGS if lags is None else lags
    ev = _events(feedback_events, own_prev)
    valid = lambda it, ts: (lambda v: v is not None and v[0] <= ts < v[1])(catalog_validity.get(it))
    tmax = max((E[-1][0] for E in ev.values()), default=0)
    tr, G = build_train(ev, POOLED_FROM, tmax + 1, lags=lags); tr = add_global(tr, G, loo=True)
    model = clogit(tr[feats].values.astype(float), tr.y.values.astype(float), tr.eid.values, l2=l2)
    vtr = utility(tr[feats].values.astype(float), model)
    m_new = (tr.never.values == 1) & (tr.lag.values == 0)
    e_new = float(np.exp(alpha * vtr[m_new]).mean()) if m_new.any() else 1.0
    fsh, fcl = G['fsh'], G['fcl']
    fe = {it: (fcl[it] + 20 * G['mf']) / (fsh[it] + 20) for it in fsh if fsh[it] >= 100}
    hits = [it for it, _ in sorted(fe.items(), key=lambda x: -x[1])[:3]]
    lastday = collections.Counter(it for E in ev.values() for e in E if e[3] and e[0] >= tmax - DAY for it in e[1])
    cons = [it for it, _ in lastday.most_common(3)]
    states = {}
    for u, E in ev.items():
        us = UState()
        for (ts, sl, c, pooled, _, ours) in E: us.update(ts, sl, c, pooled, ours)
        states[u] = us
    t1 = time.time()
    # ---- candidates per x_pred row; k = number of the user's earlier x_pred rows (staleness of the frozen state)
    xr = sorted(((u, int(ts), rowid) for rowid, u, ts in x_pred_rows), key=lambda x: (x[0], x[1]))
    rows = []; meta = []; empty = UState(); prev_u = None; k = 0
    for u, ts, rowid in xr:
        k = k + 1 if u == prev_u else 0; prev_u = u
        us = states.get(u, empty)
        past = [it for it, d in us.st.items() if d[1] > 0 and valid(it, ts)]
        if warm_only and not past: continue
        cands = list(dict.fromkeys(past + [it for it, d in us.st.items() if d[4] > 0 and d[1] == 0 and valid(it, ts)]
                                   + [it for it in hits + cons if valid(it, ts)]))
        if not cands: continue
        sbar = float(np.mean(us.pool_sizes)) if us.pool_sizes else 4.7
        for it, f in zip(cands, item_feats(us, cands, ts, k)):
            d = us.st.get(it)
            rows.append(f); meta.append((rowid, it, 0, 0, d[1] if d else 0, d[3] if d else 0, sbar))
    if not meta: return {}
    d = pd.DataFrame(meta, columns=['rowid', 'item', 'y', 'first', 'nclk', 'last_clk', 'sbar'])
    d[RAW] = np.array(rows, dtype=np.float32); d = add_global(d, G, loo=False)
    v = utility(d[feats].values.astype(float), model)
    f = d.f_pool.values.astype(float); ex = np.exp(alpha * v); r = d.rowid.values
    tot = pd.Series(f * ex).groupby(r).transform('sum').values; fs = pd.Series(f).groupby(r).transform('sum').values
    resid = np.maximum(0, d.sbar.values - 1 - (fs - f)) * e_new
    d['p'] = ex / (ex + tot - f * ex + resid)
    s_ship = (d.nclk + d.last_clk / 1e10).where(d.nclk > 0, -1)
    ship = d.loc[s_ship.groupby(r).idxmax()].set_index('rowid')
    ship = ship[s_ship.groupby(r).max() > -1]
    out = {}
    if mode == 'shipped':
        out = ship.item.to_dict()
    else:
        elig = (d.f_pool > 0.5) if mode == 'rival' else pd.Series(True, index=d.index)
        s = d.p.where(elig, -1)
        best = d.loc[s.groupby(r).idxmax()].set_index('rowid')
        sp = ship.p.reindex(best.index).values; si = ship.item.reindex(best.index).values
        for rid, bi, bp, p0, i0 in zip(best.index, best.item.values, best.p.values, sp, si):
            if i0 is not None and i0 == i0:
                out[rid] = bi if (bp >= 0 and bp - p0 >= delta) else i0
            elif not warm_only and bp >= 0:
                out[rid] = bi
    if verbose:
        print(f'bestresp2: train events {tr.eid.nunique()}, rows {len(tr)}, feats {len(feats)}, fit+feats {t1 - t0:.1f}s, cand rows {len(d)}, '
              f'total {time.time() - t0:.1f}s, switched {np.mean([out[k] != ship.item.get(k) for k in out if k in ship.index]) * 100:.1f}% of warm rows')
    return out


def run_dir(data_dir, mode='model', **kw):
    import json
    fb = [json.loads(l) for l in open(f'{data_dir}/feedback.jsonl')]
    cat = pd.read_csv(f'{data_dir}/catalog.csv'); cv = dict(zip(cat.itemID, zip(cat.valid_from, cat.valid_to)))
    xp = pd.read_csv(f'{data_dir}/x_pred.csv')
    return pick(fb, cv, xp[['rowid', 'user_id', 'timestamp']].itertuples(index=False, name=None), mode=mode, **kw)


if __name__ == '__main__':
    import sys
    out = run_dir(sys.argv[1], mode=sys.argv[2] if len(sys.argv) > 2 else 'model', verbose=True)
    print('picked rows', len(out))
