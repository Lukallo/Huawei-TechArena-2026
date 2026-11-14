"""Best response to the predicted pooled slate, model2 (drop-in for bestresp.py; numpy + pandas only).

pick(feedback_events, catalog_validity, x_pred_rows, mode='model', own_prev=None) -> {rowid: item}
Same contract as bestresp.pick. Differences from the original mode 4 (all switchable by keyword):
  feats : feature list for the conditional logit. FEATS (default) is set at the bottom of the feature section;
          BASE = the original 20 features (feats=BASE, lags=(0,) reproduces the original mode 4 exactly).
  lags  : training staleness horizons. For lag h the user state is frozen at the start of (event day - h), so the model
          also sees 1..h-day-stale features as it will at predict time (lag > 0 only when the freeze is >= 1 day into
          the pooled period).
  Each x_pred row gets k = number of the user's earlier x_pred rows (used only by the STALE feature group).
"""
import collections, math, time
import numpy as np, pandas as pd
DAY = 86400
BASE = ['lnclk', 'relmax', 'is_top', 'shown_noclk', 'never', 'lnonclk', 'lnlost', 'uctr', 'c5', 'is_last',
        'lage', 'noclk_age', 'share', 'g_ws', 'g_fe', 'never_x_fe', 'lgshow', 'f_pool', 'lnclk_x_relmax', 'margin0']
RAW = ['lnclk', 'relmax', 'is_top', 'shown_noclk', 'never', 'lnonclk', 'lnlost', 'uctr', 'c5', 'is_last', 'lage',
       'noclk_age', 'share', 'f_pool', 'margin0',
       'nclk_raw', 'lnclk_r1', 'share_r1', 'pwin', 'h2h', 'lshowage', 'lostlast', 'streak', 'invrank',
       'lnN', 'lndist', 'lgap', 'sbar_c', 'lnpool', 'since', 'nshow_raw', 'hlast', 'k']
ITEM_NEW = ['lnclk_r1', 'share_r1', 'pwin', 'h2h', 'lshowage', 'lostlast', 'streak', 'invrank']
INTER = ['top_x_lnN', 'lnclk_x_lnN', 'never_x_lnN', 'snc_x_lnN', 'lnclk_x_gap', 'last_x_gap', 'never_x_gap',
         'lnclk_x_sbar', 'never_x_sbar', 'f_x_never', 'f_x_lnclk', 'relmax_x_dist', 'top_x_dist', 'never_x_pool', 'fe_x_pool']
SEEN = ['lsince', 'lnshow', 'last_x_h', 'b_s0', 'b_s1', 'b_s2', 'b_s34', 'b_s5', 'snc_lnshow']
STALE = ['lsince_exp', 'uctr_exp', 'lnclk_x_lk', 'last_x_lk', 'top_x_lk', 'f_x_lk', 'never_x_lk', 'fnever_x_lk']
BINS = ['b_c1', 'b_c2', 'b_c3', 'b_c45', 'b_c69', 'b_c10', 'b_r1', 'b_r2', 'b_r3', 'b_f1', 'b_f2', 'b_f3']


class UState:
    __slots__ = ('st', 'clicks', 'npool', 'pool_sizes', 'last_ts', 'pclicks', 'lastpool')

    def __init__(self):
        self.st = {}; self.clicks = []; self.npool = 0; self.pool_sizes = []; self.last_ts = 0; self.pclicks = 0; self.lastpool = None

    def update(self, ts, sl, c, pooled, ours=None):
        st = self.st
        favs = 0
        for it in sl:
            d = st.get(it)
            if d is not None and d[1] > 0: favs += 1
        for it in sl:
            d = st.get(it)
            if d is None:
                d = st[it] = [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0]
            had = d[1] > 0
            d[0] += 1; d[9] = ts; d[10] += 1
            if pooled and it != ours: d[4] += 1
            if pooled and c is not None: d[6] += 1
            if c == it:
                d[1] += 1; d[3] = ts; d[10] = 0
                if pooled: d[5] += 1
                if favs - had > 0: d[7] += 1
            elif c is not None:
                d[2] += 1
                if had: d[8] += 1
        if c is not None:
            self.clicks.append(c)
            if pooled: self.pclicks += 1
        if pooled:
            self.npool += 1; self.pool_sizes.append(len(sl)); self.lastpool = (sl, c)
        self.last_ts = ts


def item_feats(us, items, ts, k=0):
    vals = [d[1] for d in us.st.values() if d[1] > 0]
    cnts = sorted(vals, reverse=True)
    nmax = cnts[0] if cnts else 0
    second = cnts[1] if len(cnts) > 1 else 0
    last5 = collections.Counter(us.clicks[-5:]); lastc = us.clicks[-1] if us.clicks else None
    N = max(len(us.clicks), 1)
    streak = 0
    for c in reversed(us.clicks):
        if c == lastc: streak += 1
        else: break
    lnN = math.log1p(len(us.clicks)); lndist = math.log1p(len(cnts))
    lgap = math.log1p(max(ts - us.last_ts, 0) / DAY) if us.last_ts else math.log1p(30.0)
    sbar_c = (sum(us.pool_sizes) / len(us.pool_sizes) - 4.7) if us.pool_sizes else 0.0
    lnpool = math.log1p(us.npool)
    lp = us.lastpool; pc = max(us.pclicks, 1)
    out = []
    for it in items:
        d = us.st.get(it)
        if d is None: nshow = nclk = lost = lastclk = npsh = pclk = pshc = w = l = lastshow = since = 0
        else: nshow, nclk, lost, lastclk, npsh, pclk, pshc, w, l, lastshow, since = d
        age = (ts - lastclk) / DAY if nclk > 0 else 30.0
        rank = 1 + sum(1 for x in cnts if x > nclk) if nclk > 0 else 0
        out.append((math.log1p(nclk), nclk / nmax if nmax > 0 else 0.0, float(nclk > 0 and nclk == nmax),
                    float(nclk == 0 and nshow > 0), float(nshow == 0), math.log1p(nshow - nclk), math.log1p(lost),
                    (nclk + 0.3) / (nshow + 1.0), last5.get(it, 0), float(it == lastc),
                    math.log1p(age) if nclk > 0 else 0.0, float(nclk == 0), nclk / N,
                    npsh / us.npool if us.npool else 0.0, float(nclk > 0 and nclk == nmax and nmax == second),
                    nclk, math.log1p(pclk), pclk / pc, (pclk + 0.3) / (pshc + 1.0) - 0.3,
                    ((w + 0.5) / (w + l + 1.0) - 0.5) if nclk > 0 else 0.0,
                    math.log1p(max(ts - lastshow, 0) / DAY) if nshow > 0 else 0.0,
                    float(lp is not None and lp[1] is not None and lp[1] != it and it in lp[0]),
                    float(streak if it == lastc else 0), 1.0 / rank if rank else 0.0,
                    lnN, lndist, lgap, sbar_c, lnpool, since, nshow,
                    math.log1p(max(ts - lastclk, 0) / 3600.0) if it == lastc else 0.0, k))
    return out


def build_train(events, t_lo, t_hi, lags=(0, 1, 2, 3)):
    """rows per (pooled clicked event, lag h, slate item); user state frozen at the start of day (event day - h).
    lag h > 0 only if the freeze is >= t_lo + 1 day (so the frozen state has pooled history)."""
    rows = []; meta = []
    gsh = collections.Counter(); gcl = collections.Counter(); fsh = collections.Counter(); fcl = collections.Counter()
    eid = 0
    for u, E in events.items():
        for h in lags:
            us = UState(); buf = []; cur = None
            for (ts, sl, c, pooled, rowid, ours) in E:
                if ts >= t_hi: break
                dd = ts // DAY
                if dd != cur:
                    keep = []
                    for b in buf:
                        if b[0] // DAY < dd - h: us.update(*b)
                        else: keep.append(b)
                    buf = keep; cur = dd
                if pooled and ts >= t_lo:
                    seen = set(i for b in buf for i in b[1])
                    firsts = [it not in us.st and it not in seen for it in sl]
                    if h == 0:
                        for it, fi in zip(sl, firsts):
                            gsh[it] += 1; gcl[it] += (c == it)
                            if fi: fsh[it] += 1; fcl[it] += (c == it)
                    if c is not None and (h == 0 or (dd - h) * DAY >= t_lo + DAY):
                        for it, fi, f in zip(sl, firsts, item_feats(us, sl, ts, len(buf))):
                            rows.append(f); meta.append((eid, u, ts, it, int(c == it), int(fi), h))
                        eid += 1
                buf.append((ts, sl, c, pooled, ours))
    df = pd.DataFrame(meta, columns=['eid', 'user', 'ts', 'item', 'y', 'first', 'lag'])
    df[RAW] = np.array(rows, dtype=np.float32)
    G = dict(gsh=gsh, gcl=gcl, fsh=fsh, fcl=fcl)
    G['mg'] = sum(gcl.values()) / max(sum(gsh.values()), 1); G['mf'] = sum(fcl.values()) / max(sum(fsh.values()), 1)
    return df, G


def add_global(df, G, loo):
    gsh = df.item.map(G['gsh']).fillna(0).values.astype(float); gcl = df.item.map(G['gcl']).fillna(0).values.astype(float)
    fsh = df.item.map(G['fsh']).fillna(0).values.astype(float); fcl = df.item.map(G['fcl']).fillna(0).values.astype(float)
    if loo:
        gsh = gsh - 1; gcl = gcl - df.y.values; fsh = fsh - df['first'].values; fcl = fcl - df.y.values * df['first'].values
    ws = (gcl + 20 * G['mg']) / (gsh + 20); fe = (fcl + 20 * G['mf']) / (fsh + 20)
    n = {}
    n['g_ws'] = np.log(ws / (1 - ws)); n['g_fe'] = np.log(fe / (1 - fe)); n['never_x_fe'] = df.never.values * n['g_fe']
    n['lgshow'] = np.log1p(gsh); n['lnclk_x_relmax'] = df.lnclk.values * df.relmax.values
    g = lambda c: df[c].values.astype(float)
    lnN = g('lnN') - 2.0; gap = g('lgap') - 0.7; sb = g('sbar_c'); ld = g('lndist') - 1.5; lpool = g('lnpool') - 2.0
    n['top_x_lnN'] = g('is_top') * lnN; n['lnclk_x_lnN'] = g('lnclk') * lnN; n['never_x_lnN'] = g('never') * lnN
    n['snc_x_lnN'] = g('shown_noclk') * lnN; n['lnclk_x_gap'] = g('lnclk') * gap; n['last_x_gap'] = g('is_last') * gap
    n['never_x_gap'] = g('never') * gap; n['lnclk_x_sbar'] = g('lnclk') * sb; n['never_x_sbar'] = g('never') * sb
    n['f_x_never'] = g('f_pool') * g('noclk_age'); n['f_x_lnclk'] = g('f_pool') * g('lnclk')
    n['relmax_x_dist'] = g('relmax') * ld; n['top_x_dist'] = g('is_top') * ld
    n['never_x_pool'] = g('never') * lpool; n['fe_x_pool'] = g('never') * n['g_fe'] * lpool
    k = g('nclk_raw'); r = g('relmax'); f = g('f_pool')
    n['b_c1'] = k == 1; n['b_c2'] = k == 2; n['b_c3'] = k == 3; n['b_c45'] = (k >= 4) & (k <= 5); n['b_c69'] = (k >= 6) & (k <= 9); n['b_c10'] = k >= 10
    n['b_r1'] = (r > 0) & (r < 0.34); n['b_r2'] = (r >= 0.34) & (r < 0.67); n['b_r3'] = (r >= 0.67) & (r < 1)
    n['b_f1'] = (f > 0) & (f <= 0.25); n['b_f2'] = (f > 0.25) & (f <= 0.6); n['b_f3'] = f > 0.6
    sn = g('since'); ns = g('nshow_raw'); kk = g('k'); clk = k > 0; lk = np.log1p(kk)
    n['lsince'] = np.log1p(sn) * clk; n['lnshow'] = np.log1p(ns); n['last_x_h'] = g('hlast') * g('is_last')
    n['b_s0'] = clk & (sn == 0); n['b_s1'] = clk & (sn == 1); n['b_s2'] = clk & (sn == 2); n['b_s34'] = clk & (sn >= 3) & (sn <= 4); n['b_s5'] = clk & (sn >= 5)
    n['snc_lnshow'] = (~clk) * np.log1p(ns)
    n['lsince_exp'] = np.log1p(sn + f * kk) * clk; n['uctr_exp'] = (k + 0.3) / (ns + f * kk + 1.0)
    n['lnclk_x_lk'] = g('lnclk') * lk; n['last_x_lk'] = g('is_last') * lk; n['top_x_lk'] = g('is_top') * lk
    n['f_x_lk'] = f * lk; n['never_x_lk'] = g('never') * lk; n['fnever_x_lk'] = f * g('noclk_age') * lk
    for c, v in n.items(): df[c] = np.asarray(v, dtype=np.float32)
    return df


def clogit(X, y, eid, l2=1.0, it=30):
    mu = X.mean(0); sd = X.std(0) + 1e-9; Z = (X - mu) / sd
    starts = np.r_[0, np.flatnonzero(eid[1:] != eid[:-1]) + 1]
    gid = np.repeat(np.arange(len(starts)), np.diff(np.r_[starts, len(eid)]))
    w = np.zeros(Z.shape[1])
    for _ in range(it):
        s = Z @ w; ex = np.exp(s - np.maximum.reduceat(s, starts)[gid]); p = ex / np.add.reduceat(ex, starts)[gid]
        zb = np.add.reduceat(p[:, None] * Z, starts)
        H = (Z * p[:, None]).T @ Z - zb.T @ zb + l2 * np.eye(Z.shape[1])
        step = np.linalg.solve(H, Z.T @ (y - p) - l2 * w); w += step
        if np.abs(step).max() < 1e-7: break
    return w, mu, sd


def utility(X, model):
    w, mu, sd = model
    return ((X - mu) / sd) @ w




# ----------------------------------------------------------------------------------------------- decision (drop-in pick)
POOLED_FROM = 1736380800      # round-1 start: events from here on are pooled multi-team slates
ALPHA, DELTA, L2 = 1.0, 0.10, 1.0
RICH = BASE + ITEM_NEW + INTER      # optional richer set (pick(..., feats=RICH)); not robustly better, see IDEAS.md
FEATS = BASE
LAGS = (0, 1)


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
