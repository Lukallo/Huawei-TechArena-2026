# Core of the best-response choice model (shared by emulation probe and bestresp.py).
# events: dict user -> list of (ts, slate tuple, click or None, is_pooled(0/1), rowid, ours_item_or_None) sorted by ts
import numpy as np, pandas as pd, math, collections

DAY = 86400
FEATS = ['lnclk', 'relmax', 'is_top', 'shown_noclk', 'never', 'lnonclk', 'lnlost', 'uctr', 'c5', 'is_last',
         'lage', 'noclk_age', 'share', 'g_ws', 'g_fe', 'never_x_fe', 'lgshow', 'f_pool', 'lnclk_x_relmax', 'margin0', 'lsince', 'since0', 'lsince_x_lnclk']


class UState:
    __slots__ = ('st', 'clicks', 'npool', 'pool_sizes')

    def __init__(self):
        self.st = {}          # item -> [nshow, nclk, lost, last_clk, npool_shown]
        self.clicks = []      # sequence of clicked items
        self.npool = 0
        self.pool_sizes = []

    def update(self, ts, sl, c, pooled, ours):
        for it in sl:
            d = self.st.get(it)
            if d is None:
                d = self.st[it] = [0, 0, 0, 0, 0, 0]
            d[0] += 1; d[5] += 1
            if pooled and it != ours:
                d[4] += 1
            if c == it:
                d[1] += 1; d[3] = ts; d[5] = 0
            elif c is not None:
                d[2] += 1
        if c is not None:
            self.clicks.append(c)
        if pooled:
            self.npool += 1; self.pool_sizes.append(len(sl))


def item_feats(us, items, ts):
    """raw per-item user features as-of state us, for items at time ts. returns list of dicts-like tuples."""
    nmax = max([d[1] for d in us.st.values()] + [0])
    cnts = sorted([d[1] for d in us.st.values() if d[1] > 0], reverse=True)
    second = cnts[1] if len(cnts) > 1 else 0
    last5 = collections.Counter(us.clicks[-5:])
    lastc = us.clicks[-1] if us.clicks else None
    N = max(len(us.clicks), 1)
    out = []
    for it in items:
        d = us.st.get(it)
        if d is None:
            nshow = nclk = lost = 0; lastclk = 0; npsh = 0; since = 0
        else:
            nshow, nclk, lost, lastclk, npsh, since = d
        never = nshow == 0
        age = (ts - lastclk) / DAY if nclk > 0 else 30.0
        out.append((math.log1p(nclk), nclk / nmax if nmax > 0 else 0.0, float(nclk > 0 and nclk == nmax),
                    float(nclk == 0 and nshow > 0), float(never), math.log1p(nshow - nclk), math.log1p(lost),
                    (nclk + 0.3) / (nshow + 1.0), last5.get(it, 0), float(it == lastc),
                    math.log1p(age) if nclk > 0 else 0.0, float(nclk == 0), nclk / N,
                    npsh / us.npool if us.npool else 0.0,
                    float(nclk > 0 and nclk == nmax and nmax == second),
                    math.log1p(since) if nclk > 0 else 0.0, float(nclk > 0 and since == 0),
                    math.log1p(since) * math.log1p(nclk) if nclk > 0 else 0.0))
    return out


RAW = ['lnclk', 'relmax', 'is_top', 'shown_noclk', 'never', 'lnonclk', 'lnlost', 'uctr', 'c5', 'is_last', 'lage',
       'noclk_age', 'share', 'f_pool', 'margin0', 'lsince', 'since0', 'lsince_x_lnclk']


def build_train(events, t_lo, t_hi):
    """per (pooled clicked event in [t_lo,t_hi), slate item) rows with as-of-day-start user features.
    Also returns item global stats from pooled events in [t_lo, t_hi) (shows, clicks, first-exposure shows/clicks)."""
    rows = []
    gsh = collections.Counter(); gcl = collections.Counter(); fsh = collections.Counter(); fcl = collections.Counter()
    eid = 0
    for u, E in events.items():
        us = UState(); buf = []; cur = None
        for (ts, sl, c, pooled, rowid, ours) in E:
            if ts >= t_hi:
                break
            dd = ts // DAY
            if dd != cur:
                for b in buf: us.update(*b)
                buf = []; cur = dd
            if pooled and ts >= t_lo:
                for it in sl:
                    gsh[it] += 1; gcl[it] += (c == it)
                    first = it not in us.st and all(it not in b[1] for b in buf)
                    if first:
                        fsh[it] += 1; fcl[it] += (c == it)
                if c is not None:
                    F = item_feats(us, sl, ts)
                    for it, f in zip(sl, F):
                        first = it not in us.st and all(it not in b[1] for b in buf)
                        rows.append((eid, u, ts, it, int(c == it), int(first)) + f)
                    eid += 1
            buf.append((ts, sl, c, pooled, ours))
    df = pd.DataFrame(rows, columns=['eid', 'user', 'ts', 'item', 'y', 'first'] + RAW)
    G = dict(gsh=gsh, gcl=gcl, fsh=fsh, fcl=fcl)
    return df, G


def add_global(df, G, loo):
    gsh = df.item.map(G['gsh']).fillna(0).values.astype(float); gcl = df.item.map(G['gcl']).fillna(0).values.astype(float)
    fsh = df.item.map(G['fsh']).fillna(0).values.astype(float); fcl = df.item.map(G['fcl']).fillna(0).values.astype(float)
    if loo:
        gsh = gsh - 1; gcl = gcl - df.y.values; fsh = fsh - df['first'].values; fcl = fcl - df.y.values * df['first'].values
    mg = G['mg']; mf = G['mf']
    ws = (gcl + 20 * mg) / (gsh + 20); fe = (fcl + 20 * mf) / (fsh + 20)
    df['g_ws'] = np.log(ws / (1 - ws)); df['g_fe'] = np.log(fe / (1 - fe))
    df['never_x_fe'] = df.never * df.g_fe
    df['lgshow'] = np.log1p(gsh)
    df['lnclk_x_relmax'] = df.lnclk * df.relmax
    return df


def finalize_G(G):
    G['mg'] = sum(G['gcl'].values()) / max(sum(G['gsh'].values()), 1)
    G['mf'] = sum(G['fcl'].values()) / max(sum(G['fsh'].values()), 1)
    return G


def clogit(X, y, eid, l2=1.0, it=25):
    """conditional logit, Newton. X standardized inside. returns (w, mu, sd)."""
    mu = X.mean(0); sd = X.std(0) + 1e-9; Z = (X - mu) / sd
    starts = np.r_[0, np.flatnonzero(eid[1:] != eid[:-1]) + 1]
    gid = np.repeat(np.arange(len(starts)), np.diff(np.r_[starts, len(eid)]))
    w = np.zeros(Z.shape[1])
    for _ in range(it):
        s = Z @ w; m = np.maximum.reduceat(s, starts)[gid]; ex = np.exp(s - m)
        p = ex / np.add.reduceat(ex, starts)[gid]
        g = Z.T @ (y - p) - l2 * w
        zb = np.add.reduceat(p[:, None] * Z, starts)  # per group mean
        H = (Z * p[:, None]).T @ Z - zb.T @ zb + l2 * np.eye(Z.shape[1])
        step = np.linalg.solve(H, g); w += step
        if np.abs(step).max() < 1e-7: break
    return w, mu, sd


def utility(X, model):
    w, mu, sd = model
    return ((X - mu) / sd) @ w
