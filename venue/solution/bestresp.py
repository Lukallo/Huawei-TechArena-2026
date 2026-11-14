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

NEW OPTIONS (calib_br; all default OFF = picks identical to the previous module):
  fpool_fix=True : rival frequency of an item = (pooled slates showing it while WE offered something else) /
                   (pooled slates on which we offered something else), when that denominator is >= FIX_MIN_DEN.
                   The old f = shows / ALL pooled slates halves f for any item we offered through a whole earlier round.
  only_us=True   : the conditional logit gets 4 extra features for the item WE put on the training slate (own_prev):
                   ou = P(no rival offered it) = 1 - (the user's full-history rival frequency of the item, counted on
                   the slates where we offered something else; 1 if there are fewer than FIX_MIN_DEN such slates),
                   ou x ln(1+clicks), ou x is_top, ou x never-shown. A candidate o is then scored as
                   P = (1 - f_o) P(o | ou = 1) + f_o P(o | ou = 0).
  calib=True     : recalibration of P for added candidates, fitted on every pooled clicked event where our own offer
                   was on the slate (exact outcome), with P computed exactly as at decision time (predicted slate from
                   the as-of-day-start state): logit P' = logit P + (1 - f_o) (t0 + t1 logit P + t2 [0 clicks] +
                   t3 is_top + t4 ln(1+clicks)).
  info=True      : returns (out, candidate DataFrame) for evaluation.
"""
import collections, math, sys, time
import numpy as np, pandas as pd

POOLED_FROM = 1736380800      # round-1 start: events from here on (rounds 1, 2, ...) are pooled multi-team slates
DAY = 86400
ALPHA, DELTA = 1.0, 0.10
MIN_TRAIN = 500                # fewer pooled clicked events than this: no fit, pick() returns {} (caller: mode 2)
FIX_MIN_DEN = 3                # fpool_fix / only_us: minimum number of pooled slates on which we offered something else
CAL_MIN_POOL = 3               # calib: use own-offer events whose user already had >= this many pooled slates
CAL_MIN_ROWS = 2000            # calib: fewer own-offer events than this -> no recalibration
RAW = ['lnclk', 'relmax', 'is_top', 'shown_noclk', 'never', 'lnonclk', 'lnlost', 'uctr', 'c5', 'is_last', 'lage',
       'noclk_age', 'share', 'f_pool', 'margin0']
FEATS = ['lnclk', 'relmax', 'is_top', 'shown_noclk', 'never', 'lnonclk', 'lnlost', 'uctr', 'c5', 'is_last',
         'lage', 'noclk_age', 'share', 'g_ws', 'g_fe', 'never_x_fe', 'lgshow', 'f_pool', 'lnclk_x_relmax', 'margin0']
OU = ['ou', 'ou_lnclk', 'ou_top', 'ou_never']


class UState:
    __slots__ = ('st', 'clicks', 'npool', 'pool_sizes', 'own', 'fix')

    def __init__(self, fix=False):
        self.st = {}; self.clicks = []; self.npool = 0; self.pool_sizes = []; self.own = {}; self.fix = fix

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
        if pooled:
            self.npool += 1; self.pool_sizes.append(len(sl))
            if ours is not None: self.own[ours] = self.own.get(ours, 0) + 1

    def fpool(self, it, npsh):
        if not self.npool: return 0.0
        if self.fix:
            den = self.npool - self.own.get(it, 0)
            if den >= FIX_MIN_DEN: return npsh / den
        return npsh / self.npool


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
                    us.fpool(it, npsh), float(nclk > 0 and nclk == nmax and nmax == second)))
    return out


def _global(df, G, loo):
    gsh = df.item.map(G['gsh']).fillna(0).values.astype(float); gcl = df.item.map(G['gcl']).fillna(0).values.astype(float)
    fsh = df.item.map(G['fsh']).fillna(0).values.astype(float); fcl = df.item.map(G['fcl']).fillna(0).values.astype(float)
    if loo is True:
        gsh = gsh - 1; gcl = gcl - df.y.values; fsh = fsh - df['first'].values; fcl = fcl - df.y.values * df['first'].values
    elif loo == 'ins':           # rows of an event's predicted slate: leave the event out only for items really on it
        i = df.ins.values; gsh = gsh - i; gcl = gcl - df.y.values * i; fsh = fsh - df['first'].values * i
        fcl = fcl - df.y.values * df['first'].values * i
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


def _lg(p):
    p = np.clip(p, 1e-4, 1 - 1e-4); return np.log(p / (1 - p))


def _calz(d, p):
    return np.c_[np.ones(len(d)), _lg(p), (d.lnclk.values == 0).astype(float), d.is_top.values, d.lnclk.values]


def _slate_p(d, util, util1, alpha, e_new):
    """P(o chosen | predicted rival slate + o) for every candidate row of d (grouped by d.rowid)."""
    v = util(d[FEATS].values.astype(float))
    f = d.f_pool.values; ex = np.exp(alpha * v); r = d.rowid.values
    tot = pd.Series(f * ex).groupby(r).transform('sum').values; fs = pd.Series(f).groupby(r).transform('sum').values
    rest = tot - f * ex + np.maximum(0, d.sbar.values - 1 - (fs - f)) * e_new
    p = ex / (ex + rest)
    if util1 is not None:        # only_us: the candidate is "only ours" with probability 1 - f
        ex1 = np.exp(alpha * util1(d)); p = (1 - f) * ex1 / (ex1 + rest) + f * p
    return p


def pick(feedback_events, catalog_validity, x_pred_rows, mode='model', warm_only=True, alpha=ALPHA, delta=DELTA,
         own_prev=None, verbose=False, only_us=False, calib=False, fpool_fix=False, info=False):
    t0 = time.time()
    ev = _events(feedback_events, own_prev)
    valid = lambda it, ts: (lambda v: v is not None and v[0] <= ts < v[1])(catalog_validity.get(it))
    # ---- training rows: pooled clicked events, user features as of the event's day start
    rows = []; gsh = collections.Counter(); gcl = collections.Counter(); fsh = collections.Counter(); fcl = collections.Counter()
    eid = 0; tmax = 0; states = {}; ourow = []; crows = []; cid = 0
    for u, E in ev.items():
        us = UState(fpool_fix); buf = []; cur = None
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
                        if it == ours: ourow.append((len(rows), u, it))
                        rows.append((eid, it, int(c == it), int(fi)) + f)
                    eid += 1
                    if calib and ours is not None and ours in sl and us.npool >= CAL_MIN_POOL:
                        J = [ours] + [it for it, d in us.st.items() if d[4] > 0 and it != ours and valid(it, ts)]
                        sbar = float(np.mean(us.pool_sizes)); sls = set(sl)
                        for it, f in zip(J, item_feats(us, J, ts)):
                            ins = it in sls
                            crows.append((cid, it, int(c == it), int(ins and firsts[sl.index(it)]), int(ins),
                                          int(it == ours), sbar) + f)
                        cid += 1
            buf.append((ts, sl, c, pooled, ours))
        for b in buf: us.update(*b)
        states[u] = us
    npe = sum(1 for E in ev.values() for e in E if e[3]); nown = sum(1 for E in ev.values() for e in E if e[3] and e[4])
    print(f'bestresp: own_prev covers {nown}/{npe} pooled events', file=sys.stderr, flush=True)
    if eid < MIN_TRAIN:              # e.g. a pre-round-only sample (no pooled slates): nothing to fit, no switch
        print(f'bestresp: {eid} pooled clicked events (< {MIN_TRAIN}): no best response, caller keeps mode 2',
              file=sys.stderr, flush=True)
        return ({}, None) if info else {}
    tr = pd.DataFrame(rows, columns=['eid', 'item', 'y', 'first'] + RAW)
    G = dict(gsh=gsh, gcl=gcl, fsh=fsh, fcl=fcl, mg=sum(gcl.values()) / max(sum(gsh.values()), 1),
             mf=sum(fcl.values()) / max(sum(fsh.values()), 1))
    tr = _global(tr, G, loo=True)
    feats = list(FEATS); util1 = None; nf = len(FEATS)
    if only_us:
        ou = np.zeros(len(tr)); nk = 0
        for i, u, it in ourow:       # P(no rival offered it) = 1 - full-history rival frequency; unknown -> 1
            us = states[u]; den = us.npool - us.own.get(it, 0)
            ou[i] = 1.0 - us.st[it][4] / den if den >= FIX_MIN_DEN else 1.0; nk += den >= FIX_MIN_DEN
        tr['ou'] = ou; tr['ou_lnclk'] = ou * tr.lnclk; tr['ou_top'] = ou * tr.is_top; tr['ou_never'] = ou * tr.never
        feats = FEATS + OU
        print(f'bestresp: only_us rows {len(ourow)} (rival status known for {nk}), mean ou '
              f'{ou[[i for i, _, _ in ourow]].mean() if ourow else 0:.3f}', file=sys.stderr, flush=True)
    w, mu, sd = _clogit(tr[feats].values.astype(float), tr.y.values.astype(float), tr.eid.values)
    b0 = -float((mu[nf:] / sd[nf:]) @ w[nf:]) if only_us else 0.0
    util = lambda X: ((X - mu[:nf]) / sd[:nf]) @ w[:nf] + b0          # utility with ou = 0 (a rival-offered item)
    if only_us:
        wo = w[nf:] / sd[nf:]
        util1 = lambda d: (util(d[FEATS].values.astype(float)) + wo[0] + wo[1] * d.lnclk.values + wo[2] * d.is_top.values
                           + wo[3] * d.never.values)
        print(f'bestresp: only_us raw coefficients (ou, ou x lnclk, ou x top, ou x never) {np.round(wo, 3).tolist()}',
              file=sys.stderr, flush=True)
    vtr = util(tr[FEATS].values.astype(float))
    nv = (tr.never.values == 1) & (tr.ou.values == 0) if only_us else (tr.never.values == 1)
    e_new = float(np.exp(alpha * vtr[nv]).mean())
    theta = None
    if calib and cid >= CAL_MIN_ROWS:
        cd = pd.DataFrame(crows, columns=['rowid', 'item', 'y', 'first', 'ins', 'isx', 'sbar'] + RAW)
        cd = _global(cd, G, loo='ins')
        cd['p'] = _slate_p(cd, util, util1, alpha, e_new)
        cx = cd[cd.isx == 1]; Z = _calz(cx, cx.p.values) * (1 - cx.f_pool.values)[:, None]
        off = _lg(cx.p.values); yy = cx.y.values.astype(float); theta = np.zeros(Z.shape[1]); R = 1.0 * np.eye(Z.shape[1])
        for _ in range(30):
            q = 1 / (1 + np.exp(-(off + Z @ theta)))
            st = np.linalg.solve((Z * (q * (1 - q))[:, None]).T @ Z + R, Z.T @ (yy - q) - R @ theta); theta += st
            if np.abs(st).max() < 1e-8: break
        print(f'bestresp: calib on {len(cx)} own-offer events: mean P {cx.p.mean():.3f}, won {yy.mean():.3f}, theta '
              f'{np.round(theta, 3).tolist()}', file=sys.stderr, flush=True)
    elif calib:
        print(f'bestresp: calib skipped ({cid} own-offer events < {CAL_MIN_ROWS})', file=sys.stderr, flush=True)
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
        for it, f in zip(cands, item_feats(us, cands, ts)):
            d = us.st.get(it)
            crow.append((rowid, it, 0, 0, d[1] if d else 0, d[3] if d else 0, sbar) + f)
    if not crow: return ({}, None) if info else {}
    d = pd.DataFrame(crow, columns=['rowid', 'item', 'y', 'first', 'nclk', 'last_clk', 'sbar'] + RAW)
    d = _global(d, G, loo=False)
    d['p'] = _slate_p(d, util, util1, alpha, e_new); r = d.rowid.values
    if theta is not None:
        d['p_raw'] = d.p
        d['p'] = 1 / (1 + np.exp(-(_lg(d.p.values) + (1 - d.f_pool.values) * (_calz(d, d.p.values) @ theta))))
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
        for rid, b in best.iterrows():
            if rid in ship.index:
                sp = ship.at[rid, 'p']
                out[rid] = b['item'] if (b['p'] >= 0 and b['p'] - sp >= delta) else ship.at[rid, 'item']
            elif not warm_only and b['p'] >= 0:
                out[rid] = b['item']
    if verbose:
        print(f'bestresp: train events {eid}, rows {len(tr)}, fit+feats {t1 - t0:.1f}s, cand rows {len(d)}, total {time.time() - t0:.1f}s, '
              f'switched {np.mean([out[k] != ship.item.get(k) for k in out if k in ship.index]) * 100:.1f}% of warm rows')
    if info:
        return out, d[['rowid', 'item', 'nclk', 'last_clk', 'f_pool', 'never', 'is_top', 'lnclk', 'p']
                      + (['p_raw'] if theta is not None else [])]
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
