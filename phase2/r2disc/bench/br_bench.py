"""BENCH COPY of r2disc/upgrade/bestresp.py (= shipped bestresp + tie_decay/bag, defaults identical) with
return_table=True -> (candidate table with p, meta). Used only by bench.py."""
"""Best response to the predicted pooled slate (self-contained; numpy + pandas only).

pick(feedback_events, catalog_validity, x_pred_rows, mode='model') -> {rowid: item or None}

  feedback_events : iterable of dicts with keys user_id, timestamp, displayed_items, clicked_item (feedback.jsonl rows)
  catalog_validity: dict item -> (valid_from, valid_to)   (valid iff valid_from <= ts < valid_to)
  x_pred_rows     : iterable of (rowid, user_id, timestamp)
  mode            : 'model'   -> argmax over candidates of P(o chosen | predicted rival slate + o), switch away from
                                 the shipped pick only if the gain >= DELTA (default 0.10)
                    'rival'   -> same, but may only switch to items the user's rivals offered on > 50 % of the
                                 user's earlier pooled slates (lower-bound-safe variant)
                    'shipped' -> most-clicked valid past click, tie -> most recent click (reference)
  Rows whose user has no valid past click get None (caller keeps its cold-start lane), unless warm_only=False.

Model: conditional logit (per-event softmax) on per-(event, item) user-history features, trained on every pooled
(multi-team) clicked event in the feedback with features as of the start of the event's UTC day.
Predicted slate of a test row: every item seen on that user's pooled slates, included with probability = share of
those slates that contained it; unseen remainder of the expected slate size gets the mean never-seen utility.
"""
import collections, math, sys, time
import numpy as np, pandas as pd

POOLED_FROM = 1736380800      # round-1 start: events from here on (rounds 1, 2, ...) are pooled multi-team slates
DAY = 86400
ALPHA, DELTA = 1.0, 0.10
MIN_TRAIN = 500                # fewer pooled clicked events than this: no fit, pick() returns {} (caller: mode 2)
RAW = ['lnclk', 'relmax', 'is_top', 'shown_noclk', 'never', 'lnonclk', 'lnlost', 'uctr', 'c5', 'is_last', 'lage',
       'noclk_age', 'share', 'f_pool', 'margin0']
FEATS = ['lnclk', 'relmax', 'is_top', 'shown_noclk', 'never', 'lnonclk', 'lnlost', 'uctr', 'c5', 'is_last',
         'lage', 'noclk_age', 'share', 'g_ws', 'g_fe', 'never_x_fe', 'lgshow', 'f_pool', 'lnclk_x_relmax', 'margin0']


class UState:
    __slots__ = ('st', 'clicks', 'npool', 'pool_sizes')

    def __init__(self):
        self.st = {}; self.clicks = []; self.npool = 0; self.pool_sizes = []

    def update(self, ts, sl, c, pooled, ours=None):
        for it in sl:
            d = self.st.get(it)
            if d is None:
                d = self.st[it] = [0, 0, 0, 0, 0]
            d[0] += 1
            if pooled and it != ours: d[4] += 1
            if c == it: d[1] += 1; d[3] = ts
            elif c is not None: d[2] += 1
        if c is not None: self.clicks.append(c)
        if pooled: self.npool += 1; self.pool_sizes.append(len(sl))


def item_feats(us, items, ts):
    nmax = max([d[1] for d in us.st.values()] + [0])
    cnts = sorted([d[1] for d in us.st.values() if d[1] > 0], reverse=True)
    second = cnts[1] if len(cnts) > 1 else 0
    last5 = collections.Counter(us.clicks[-5:]); lastc = us.clicks[-1] if us.clicks else None
    N = max(len(us.clicks), 1); out = []
    for it in items:
        d = us.st.get(it)
        nshow, nclk, lost, lastclk, npsh = d if d is not None else (0, 0, 0, 0, 0)
        age = (ts - lastclk) / DAY if nclk > 0 else 30.0
        out.append((math.log1p(nclk), nclk / nmax if nmax > 0 else 0.0, float(nclk > 0 and nclk == nmax),
                    float(nclk == 0 and nshow > 0), float(nshow == 0), math.log1p(nshow - nclk), math.log1p(lost),
                    (nclk + 0.3) / (nshow + 1.0), last5.get(it, 0), float(it == lastc),
                    math.log1p(age) if nclk > 0 else 0.0, float(nclk == 0), nclk / N,
                    npsh / us.npool if us.npool else 0.0, float(nclk > 0 and nclk == nmax and nmax == second)))
    return out


def _global(df, G, loo):
    gsh = df.item.map(G['gsh']).fillna(0).values.astype(float); gcl = df.item.map(G['gcl']).fillna(0).values.astype(float)
    fsh = df.item.map(G['fsh']).fillna(0).values.astype(float); fcl = df.item.map(G['fcl']).fillna(0).values.astype(float)
    if loo:
        gsh = gsh - 1; gcl = gcl - df.y.values; fsh = fsh - df['first'].values; fcl = fcl - df.y.values * df['first'].values
    ws = (gcl + 20 * G['mg']) / (gsh + 20); fe = (fcl + 20 * G['mf']) / (fsh + 20)
    df['g_ws'] = np.log(ws / (1 - ws)); df['g_fe'] = np.log(fe / (1 - fe)); df['never_x_fe'] = df.never * df.g_fe
    df['lgshow'] = np.log1p(gsh); df['lnclk_x_relmax'] = df.lnclk * df.relmax
    return df


def _clogit(X, y, eid, l2=1.0, it=25):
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


def _events(feedback_events, own_prev=None):
    ev = collections.defaultdict(list)
    for e in feedback_events:
        ts = int(e['timestamp']); c = e.get('clicked_item') or None
        ours = own_prev.get(e.get('event_id')) if own_prev else None
        ev[e['user_id']].append((ts, tuple(e['displayed_items']), c, int(ts >= POOLED_FROM), ours))
    for u in ev: ev[u].sort(key=lambda x: x[0])
    return ev


def pick(feedback_events, catalog_validity, x_pred_rows, mode='model', warm_only=True, alpha=ALPHA, delta=DELTA,
         own_prev=None, verbose=False, tie_decay=None, bag=0, bag_seed=0, return_table=False, table_td=0.95):
    """tie_decay: None -> shipped rule breaks click-count ties by most recent click (base). A float d (e.g. 0.95) ->
    ties broken by sum over the user's clicks of the item of d**(number of the user's later clicks); count stays primary.
    bag: 0 -> one clogit fit (base). K > 0 -> utility = mean of K fits on user-bootstrap resamples of the training events."""
    t0 = time.time()
    ev = _events(feedback_events, own_prev)
    valid = lambda it, ts: (lambda v: v is not None and v[0] <= ts < v[1])(catalog_validity.get(it))
    # ---- training rows: pooled clicked events, user features as of the event's day start
    rows = []; gsh = collections.Counter(); gcl = collections.Counter(); fsh = collections.Counter(); fcl = collections.Counter()
    eid = 0; tmax = 0; states = {}; eid_user = []
    for u, E in ev.items():
        us = UState(); buf = []; cur = None
        for (ts, sl, c, pooled, ours) in E:
            tmax = max(tmax, ts); dd = ts // DAY
            if dd != cur:
                for b in buf: us.update(*b)
                buf = []; cur = dd
            if pooled:
                seen_today = set(i for b in buf for i in b[1])
                firsts = [it not in us.st and it not in seen_today for it in sl]
                for it, fi in zip(sl, firsts):
                    gsh[it] += 1; gcl[it] += (c == it)
                    if fi: fsh[it] += 1; fcl[it] += (c == it)
                if c is not None:
                    for it, fi, f in zip(sl, firsts, item_feats(us, sl, ts)):
                        rows.append((eid, it, int(c == it), int(fi)) + f)
                    eid += 1; eid_user.append(len(states))
            buf.append((ts, sl, c, pooled, ours))
        for b in buf: us.update(*b)
        states[u] = us
    npe = sum(1 for E in ev.values() for e in E if e[3]); nown = sum(1 for E in ev.values() for e in E if e[3] and e[4])
    print(f'bestresp: own_prev covers {nown}/{npe} pooled events', file=sys.stderr, flush=True)
    if eid < MIN_TRAIN:              # e.g. a pre-round-only sample (no pooled slates): nothing to fit, no switch
        print(f'bestresp: {eid} pooled clicked events (< {MIN_TRAIN}): no best response, caller keeps mode 2',
              file=sys.stderr, flush=True)
        return (None, {}) if return_table else {}
    tr = pd.DataFrame(rows, columns=['eid', 'item', 'y', 'first'] + RAW)
    G = dict(gsh=gsh, gcl=gcl, fsh=fsh, fcl=fcl, mg=sum(gcl.values()) / max(sum(gsh.values()), 1),
             mf=sum(fcl.values()) / max(sum(fsh.values()), 1))
    tr = _global(tr, G, loo=True)
    Xtr = tr[FEATS].values.astype(float); ytr = tr.y.values.astype(float); etr = tr.eid.values
    if bag and bag > 0:
        uid = np.asarray(eid_user)[etr]; nu = int(uid.max()) + 1
        order = np.argsort(uid, kind='stable'); bnd = np.r_[0, np.cumsum(np.bincount(uid, minlength=nu))]
        fits = []
        for k in range(int(bag)):
            su = np.random.default_rng(bag_seed + 100 + k).integers(0, nu, nu)
            ln = bnd[su + 1] - bnd[su]; idx = np.concatenate([order[bnd[s_]:bnd[s_ + 1]] for s_ in su])
            ebs = etr[idx].astype(np.int64) + np.repeat(np.arange(nu, dtype=np.int64), ln) * (int(etr.max()) + 1)
            fits.append(_clogit(Xtr[idx], ytr[idx], ebs))
        util = lambda X: np.mean([((X - m_) / s_) @ w_ for w_, m_, s_ in fits], axis=0)
    else:
        w, mu, sd = _clogit(Xtr, ytr, etr)
        util = lambda X: ((X - mu) / sd) @ w
    vtr = util(Xtr); e_new = float(np.exp(alpha * vtr[tr.never.values == 1]).mean())
    fe = {it: (fcl[it] + 20 * G['mf']) / (fsh[it] + 20) for it in fsh if fsh[it] >= 100}
    hits = [it for it, _ in sorted(fe.items(), key=lambda x: -x[1])[:3]]
    lastday = collections.Counter(it for E in ev.values() for e in E if e[3] and e[0] >= tmax - DAY for it in e[1])
    cons = [it for it, _ in lastday.most_common(3)]
    t1 = time.time()
    # ---- candidates per x_pred row
    crow = []
    empty = UState()
    for rowid, u, ts in x_pred_rows:
        ts = int(ts); us = states.get(u, empty)
        past = [it for it, d in us.st.items() if d[1] > 0 and valid(it, ts)]
        if warm_only and not past: continue
        cands = list(dict.fromkeys(past + [it for it, d in us.st.items() if d[4] > 0 and d[1] == 0 and valid(it, ts)]
                                   + [it for it in hits + cons if valid(it, ts)]))
        if not cands: continue
        sbar = float(np.mean(us.pool_sizes)) if us.pool_sizes else 4.7
        tdu = {}
        if tie_decay is not None or return_table:
            n = len(us.clicks); _tdd = tie_decay if tie_decay is not None else table_td
            for k_, c_ in enumerate(us.clicks): tdu[c_] = tdu.get(c_, 0.0) + _tdd ** (n - 1 - k_)
        for it, f in zip(cands, item_feats(us, cands, ts)):
            d = us.st.get(it)
            crow.append((rowid, it, 0, 0, d[1] if d else 0, d[3] if d else 0, sbar, tdu.get(it, 0.0)) + f)
    if not crow: return (None, {}) if return_table else {}
    d = pd.DataFrame(crow, columns=['rowid', 'item', 'y', 'first', 'nclk', 'last_clk', 'sbar', 'td'] + RAW)
    d = _global(d, G, loo=False)
    v = util(d[FEATS].values.astype(float))
    f = d.f_pool.values; ex = np.exp(alpha * v); r = d.rowid.values
    tot = pd.Series(f * ex).groupby(r).transform('sum').values; fs = pd.Series(f).groupby(r).transform('sum').values
    resid = np.maximum(0, d.sbar.values - 1 - (fs - f)) * e_new
    d['p'] = ex / (ex + tot - f * ex + resid)
    if return_table:
        return d, dict(e_new=e_new, hits=hits, cons=cons, train_events=eid)
    if tie_decay is None:
        s_ship = (d.nclk + d.last_clk / 1e10).where(d.nclk > 0, -1)
    else:                            # td <= 1/(1-decay): scaled into [0, 0.5) so the click count stays primary
        s_ship = (d.nclk + d.td * (1 - tie_decay) / 2 + d.last_clk / 1e12).where(d.nclk > 0, -1)
    ship = d.loc[s_ship.groupby(r).idxmax()].set_index('rowid')
    ship = ship[s_ship.groupby(r).max() > -1]
    out = {}
    if mode == 'shipped':
        out = ship.item.to_dict()
    else:
        elig = (d.f_pool > 0.5) if mode == 'rival' else pd.Series(True, index=d.index)
        s = d.p.where(elig, -1)
        best = d.loc[s.groupby(r).idxmax()].set_index('rowid')
        for rid, b in best.iterrows():
            if rid in ship.index:
                sp = ship.at[rid, 'p']
                out[rid] = b['item'] if (b['p'] >= 0 and b['p'] - sp >= delta) else ship.at[rid, 'item']
            elif not warm_only and b['p'] >= 0:
                out[rid] = b['item']
    if verbose:
        print(f'bestresp: train events {eid}, rows {len(tr)}, fit+feats {t1 - t0:.1f}s, cand rows {len(d)}, total {time.time() - t0:.1f}s, '
              f'switched {np.mean([out[k] != ship.item.get(k) for k in out if k in ship.index]) * 100:.1f}% of warm rows')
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
