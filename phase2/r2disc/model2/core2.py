# Extended choice-model core (model2). events: user -> list of (ts, slate, click, pooled, rowid, ours)
import numpy as np, pandas as pd, math, collections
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


def ll_top1(v, y, eid):
    """per-event log-lik of the clicked item and top-1 hit (eid contiguous)."""
    starts = np.r_[0, np.flatnonzero(eid[1:] != eid[:-1]) + 1]
    gid = np.repeat(np.arange(len(starts)), np.diff(np.r_[starts, len(eid)]))
    m = np.maximum.reduceat(v, starts)[gid]; ex = np.exp(v - m); p = ex / np.add.reduceat(ex, starts)[gid]
    ll = np.log(np.maximum(p[y == 1], 1e-12))
    top = (v == m) & (y == 1)
    return ll, np.add.reduceat(top.astype(float), starts)
