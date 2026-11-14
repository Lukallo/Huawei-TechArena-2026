"""In-round rollout simulator (self-contained; numpy + pandas only).

pick(feedback_events, catalog_validity, x_pred_rows, own_prev=None, policy='greedy', ...) -> {rowid: item}
Same conventions as bestresp.pick (warm rows only unless warm_only=False).

1. FRESH-state choice model: conditional logit with a no-click alternative, one softmax per pooled event, item/user
   state as of the event's exact time (clicks of i, exposures of i since its last click, hours since last click of i,
   is-last-click, hours since the user's last click, never-shown, ...).  Trained on every pooled event in the feedback.
2. ROLLOUT: every test user's rows are walked in time order, N Monte-Carlo copies of the user state; at each row the
   rival slate is one of the user's earlier pooled slates (our own earlier offer removed) drawn at random, plus OUR
   offer; the click is sampled from the fresh model and the state is updated (exposures for every slate item, click).
3. POLICY: our offer for a row is ONE item (it cannot depend on the simulated state), chosen to maximise the
   MC-average P(our item is clicked) at that row ('greedy'); or the best single item for all rows of the user
   ('const'); or the better of the two per user ('best').  Optional guard: leave the mode-2 item ("most clicked valid
   past click") unless the gain in P is >= delta.
"""
import collections, math, time
import numpy as np, pandas as pd

POOLED_FROM = 1736380800
DAY = 86400.0
HOUR = 3600.0
KMAX = 32          # item universe per user
PMAX = 40          # last pooled slates kept per user for rival-slate sampling
NI = 21            # number of item features
NC = 8             # number of no-click features


RICH = True       # mode-4 style features: rival frequency, losses, smoothed user-item CTR
EXTRA = False     # timestamp-only features (item age since valid_from, gap since the user's previous row)


def item_cols(nclk, nshow, since, dti, is_last, nmax, N, dtu, g_ws, g_fe, lgshow, age=None, gap=None, lag=None, fpool=None, lost=None):
    """Generator of item feature columns (any broadcastable shape). dti/dtu in hours."""
    clicked = (nclk > 0)
    never = (nshow == 0)
    relmax = np.where(nmax > 0, nclk / np.maximum(nmax, 1), 0.0)
    top = clicked & (nclk == nmax)
    lnclk = np.log1p(nclk)
    yield lnclk
    yield relmax
    yield top * 1.0
    yield is_last * 1.0
    yield clicked * np.log1p(since)
    yield (clicked & (since == 0)) * 1.0
    yield (clicked & (since >= 4)) * 1.0
    yield (~clicked) * np.log1p(nshow)
    yield ((~clicked) & (~never)) * 1.0
    yield never * 1.0
    yield clicked * np.log1p(dti)
    yield is_last * np.log1p(dtu)
    yield clicked * np.log1p(dtu)
    yield g_ws + 0.0 * nclk
    yield g_fe + 0.0 * nclk
    yield never * g_fe
    yield lgshow + 0.0 * nclk
    yield nclk / np.maximum(N, 1)
    yield np.log1p(np.maximum(nshow - nclk, 0))
    yield lnclk * relmax
    yield (is_last * top) * 1.0
    if RICH:
        yield fpool + 0.0 * nclk
        yield np.log1p(lost)
        yield (nclk + 0.3) / (nshow + 1.0)
        yield fpool * clicked
    if EXTRA in (True, 'age'):
        yield np.log1p(age) + 0.0 * nclk
        yield (age < 24) + 0.0 * nclk
        yield (age < 72) + 0.0 * nclk
        yield never * np.log1p(age)
    if EXTRA == 'lag':
        L = np.log1p(lag / 24.0)
        yield L * lnclk
        yield L * top
        yield L * is_last
        yield L * never
        yield L * ((~clicked) & (~never))
        yield L * relmax
        yield L * clicked * np.log1p(dti)
    if EXTRA in (True, 'gap'):
        lg_ = np.log1p(gap)
        yield clicked * lg_
        yield top * lg_
        yield never * lg_
        yield is_last * lg_
        yield is_last * (gap < 1.0)


def nc_cols(dtu, hasu, npool, npoolclk, size, ncl_on, last_on, N):
    """No-click alternative feature columns."""
    yield 1.0 + 0.0 * dtu
    yield hasu * np.log1p(dtu)
    yield (1.0 - hasu)
    yield (npoolclk + 1.0) / (npool + 2.0)
    yield np.log(np.maximum(size, 1.0))
    yield np.log1p(ncl_on)
    yield last_on * 1.0
    yield np.log1p(N)


def _clogit(X, y, eid, l2=1.0, it=30):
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
    return w / sd          # raw-scale coefficients (the mean shift cancels inside a softmax)


def _events(feedback_events, own_prev=None):
    ev = collections.defaultdict(list)
    for e in feedback_events:
        ts = int(e['timestamp']); c = e.get('clicked_item') or None
        ours = own_prev.get(e.get('event_id')) if own_prev else None
        ev[e['user_id']].append((ts, tuple(e['displayed_items']), c, int(ts >= POOLED_FROM), ours))
    for u in ev: ev[u].sort(key=lambda x: x[0])
    return ev


class U:
    __slots__ = ('st', 'N', 'lastc', 'tlast', 'npool', 'npoolclk', 'slates', 'tprev')

    def __init__(self):
        self.st = {}; self.N = 0; self.lastc = None; self.tlast = 0; self.npool = 0; self.npoolclk = 0; self.slates = []; self.tprev = 0

    def copy(self):
        o = U(); o.st = {k: list(v) for k, v in self.st.items()}; o.N = self.N; o.lastc = self.lastc; o.tlast = self.tlast
        o.npool = self.npool; o.npoolclk = self.npoolclk; o.tprev = self.tprev
        return o

    def update(self, ts, sl, c, pooled, ours):
        self.tprev = ts
        for it in sl:
            d = self.st.get(it)
            if d is None: d = self.st[it] = [0, 0, 0, 0, 0, 0]   # nshow, nclk, since, tlast, rival pooled shows, losses
            d[0] += 1; d[2] += 1
            if pooled and it != ours: d[4] += 1
            if c == it: d[1] += 1; d[2] = 0; d[3] = ts
            elif c is not None: d[5] += 1
        if c is not None: self.N += 1; self.lastc = c; self.tlast = ts
        if pooled:
            self.npool += 1; self.npoolclk += (c is not None)
            self.slates.append(tuple(i for i in sl if i != ours))


def fit(ev, verbose=False, cv=None, lag=False, maxsnap=6):
    """One pass over the events: fresh-state training rows + final user states. Returns model dict, states."""
    R = []; NCR = []; items = []; gsh = collections.Counter(); gcl = collections.Counter()
    fsh = collections.Counter(); fcl = collections.Counter(); eid = 0; states = {}; tmax = 0
    for u, E in ev.items():
        us = U(); snaps = []
        for (ts, sl, c, pooled, ours) in E:
            if ts > tmax: tmax = ts
            if pooled:
                if lag:      # frozen snapshots of the user state at every day boundary (lag-matched training)
                    k = int((ts - POOLED_FROM) // DAY)
                    while len(snaps) <= k: snaps.append((POOLED_FROM + len(snaps) * DAY, us.copy()))
                    views = snaps[-maxsnap:]
                else:
                    views = [(ts, us)]
                firsts = [it not in us.st for it in sl]
                for it, fi in zip(sl, firsts):
                    y = int(c == it); gsh[it] += 1; gcl[it] += y
                    if fi: fsh[it] += 1; fcl[it] += y
                gap = min((ts - us.tprev) / HOUR, 720.0) if us.tprev else 720.0
                for F, sn in views:
                    st = sn.st
                    nmax = max([d[1] for d in st.values()] + [0])
                    dtu = min((ts - sn.tlast) / HOUR, 720.0) if sn.N else 0.0
                    ncl_on = 0; last_on = 0; lg_h = (ts - F) / HOUR
                    for it, fi in zip(sl, firsts):
                        d = st.get(it)
                        nshow, nclk, since, tl, npsh, lost = d if d is not None else (0, 0, 0, 0, 0, 0)
                        y = int(c == it); il = int(it == sn.lastc)
                        ncl_on += nclk > 0; last_on |= il
                        R.append((eid, y, int(fi), nclk, nshow, since, min((ts - tl) / HOUR, 720.0) if nclk else 0.0, il, nmax,
                                  sn.N, dtu, min(max((ts - cv[it][0]) / HOUR, 0.0), 1e4) if (cv and it in cv) else 1e4, gap, lg_h,
                                  npsh / sn.npool if sn.npool else 0.0, lost))
                        items.append(it)
                    NCR.append((eid, int(c is None), dtu, float(sn.N > 0), sn.npool, sn.npoolclk, len(sl), ncl_on, last_on, sn.N))
                    eid += 1
            us.update(ts, sl, c, pooled, ours)
        states[u] = us
    R = np.array(R, dtype=float); NCR = np.array(NCR, dtype=float); items = np.array(items, dtype=object)
    mg = sum(gcl.values()) / max(sum(gsh.values()), 1); mf = sum(fcl.values()) / max(sum(fsh.values()), 1)
    G = dict(gsh=gsh, gcl=gcl, fsh=fsh, fcl=fcl, mg=mg, mf=mf)
    s = pd.Series(items)
    a = s.map(gsh).values.astype(float) - 1; b = s.map(gcl).values.astype(float) - R[:, 1]
    f1 = s.map(fsh).values.astype(float) - R[:, 2]; f2 = s.map(fcl).values.astype(float) - R[:, 1] * R[:, 2]
    ws = (b + 20 * mg) / (a + 20); fe = (f2 + 20 * mf) / (f1 + 20)
    XI = np.stack(list(item_cols(R[:, 3], R[:, 4], R[:, 5], R[:, 6], R[:, 7] > 0, R[:, 8], R[:, 9], R[:, 10],
                                 np.log(ws / (1 - ws)), np.log(fe / (1 - fe)), np.log1p(a), R[:, 11], R[:, 12], R[:, 13], R[:, 14], R[:, 15])), 1)
    NI = XI.shape[1]
    XN = np.stack(list(nc_cols(NCR[:, 2], NCR[:, 3], NCR[:, 4], NCR[:, 5], NCR[:, 6], NCR[:, 7], NCR[:, 8], NCR[:, 9])), 1)
    X = np.zeros((len(R) + len(NCR), NI + NC)); e = np.r_[R[:, 0], NCR[:, 0]]; y = np.r_[R[:, 1], NCR[:, 1]]
    X[:len(R), :NI] = XI; X[len(R):, NI:] = XN
    o = np.argsort(e, kind='stable'); X = X[o]; e = e[o]; y = y[o]
    b = _clogit(X, y, e)
    vi = XI @ b[:NI]
    never = R[:, 4] == 0
    e_new = float(np.exp(vi[never]).mean()) if never.any() else float(np.exp(vi).mean())
    fe_d = {it: (fcl[it] + 20 * mf) / (fsh[it] + 20) for it in fsh if fsh[it] >= 100}
    hits = [it for it, _ in sorted(fe_d.items(), key=lambda x: -x[1])[:3]]
    lastday = collections.Counter(it for E in ev.values() for x in E if x[3] and x[0] >= tmax - DAY for it in x[1])
    cons = [it for it, _ in lastday.most_common(3)]
    M = dict(tmax=tmax, bi=b[:NI], bn=b[NI:], e_new=e_new, G=G, hits=hits, cons=cons, n_events=eid)
    if verbose:
        vn = XN @ b[NI:]
        print(f'fresh model: {eid} pooled events, {len(R)} item rows, e_new {e_new:.3f}, no-click rate {NCR[:, 1].mean():.3f}')
    return M, states


def gstat(M, it):
    G = M['G']; a = G['gsh'].get(it, 0); b = G['gcl'].get(it, 0); f1 = G['fsh'].get(it, 0); f2 = G['fcl'].get(it, 0)
    ws = (b + 20 * G['mg']) / (a + 20); fe = (f2 + 20 * G['mf']) / (f1 + 20)
    return math.log(ws / (1 - ws)), math.log(fe / (1 - fe)), math.log1p(a)


class Sim:
    """Vectorised rollout over all users. Arrays: users (Un), rows (S), universe (K), MC copies (N)."""

    def __init__(self, M, states, catalog_validity, x_pred_rows, warm_only=True, N=32, seed=0, t0=POOLED_FROM,
                 recent=PMAX, gen_scale=1.0):
        self.M = M; self.N = N; self.gen_scale = gen_scale
        byu = collections.defaultdict(list)
        for rowid, u, ts in x_pred_rows: byu[u].append((int(ts), rowid))
        empty = U(); users = []; uni = []
        hc = M['hits'] + M['cons']; cv = catalog_validity
        for u, rows in byu.items():
            us = states.get(u, empty); rows.sort(); tmin = rows[0][0]; tmx = rows[-1][0]
            def ok(it):
                v = cv.get(it); return v is not None and v[0] <= tmx and tmin < v[1]
            past = sorted([it for it, d in us.st.items() if d[1] > 0], key=lambda it: (-us.st[it][1], -us.st[it][3]))
            if warm_only and not any(ok(it) for it in past): continue
            riv = sorted([it for it, d in us.st.items() if d[4] > 0 and d[1] == 0], key=lambda it: -us.st[it][4])
            # past clicks stay in the universe even if invalid (they carry state: is-last, max clicks)
            items = list(dict.fromkeys(past + riv + [it for it in hc if ok(it)]))[:KMAX]
            users.append((u, rows, us)); uni.append(items)
        Un = len(users); S = max([len(r) for _, r, _ in users] + [1]); K = max([len(x) for x in uni] + [1])
        self.Un, self.S, self.K = Un, S, K; self.users = users; self.uni = uni
        f32 = np.float32
        ts = np.zeros((Un, S)); act = np.zeros((Un, S), bool); rowid = np.empty((Un, S), dtype=object)
        valid = np.zeros((Un, S, K), bool); exists = np.zeros((Un, K), bool)
        nclk = np.zeros((Un, K), f32); nshow = np.zeros((Un, K), f32); since = np.zeros((Un, K), f32); tl = np.zeros((Un, K), f32)
        npsh = np.zeros((Un, K), f32); lost = np.zeros((Un, K), f32)
        gw = np.zeros((Un, K), f32); gf = np.zeros((Un, K), f32); lg = np.zeros((Un, K), f32)
        vf = np.full((Un, K), -1e4, f32); tprev = np.zeros((Un, S))
        lastk = np.full(Un, -1); tul = np.zeros(Un, f32); NN = np.zeros(Un, f32); npool = np.zeros(Un, f32); npc = np.zeros(Un, f32)
        P = max([min(len(us.slates), recent) for _, _, us in users] + [1])
        RS = np.zeros((Un, P, K), bool); RG = np.zeros((Un, P), f32); nP = np.ones(Un, int)
        gcache = {}
        for i, ((u, rows, us), items) in enumerate(zip(users, uni)):
            for s, (t, r) in enumerate(rows):
                ts[i, s] = t; act[i, s] = True; rowid[i, s] = r
                tprev[i, s] = rows[s - 1][0] if s else (us.tprev if us.tprev else t - 720 * HOUR)
            pos = {it: k for k, it in enumerate(items)}
            for k, it in enumerate(items):
                exists[i, k] = True
                d = us.st.get(it)
                if d is not None:
                    nshow[i, k] = d[0]; nclk[i, k] = d[1]; since[i, k] = d[2]; tl[i, k] = (d[3] - t0) / HOUR; npsh[i, k] = d[4]; lost[i, k] = d[5]
                g = gcache.get(it)
                if g is None: g = gcache[it] = gstat(M, it)
                gw[i, k], gf[i, k], lg[i, k] = g
                v = cv.get(it)
                if v is not None:
                    vf[i, k] = (v[0] - t0) / HOUR
                    for s, (t, r) in enumerate(rows): valid[i, s, k] = v[0] <= t < v[1]
            lastk[i] = pos.get(us.lastc, -1) if us.lastc is not None else -1
            tul[i] = (us.tlast - t0) / HOUR; NN[i] = us.N; npool[i] = us.npool; npc[i] = us.npoolclk
            sl = us.slates[-recent:]
            if sl:
                nP[i] = len(sl)
                for p, s_ in enumerate(sl):
                    for it in s_:
                        k = pos.get(it)
                        if k is None: RG[i, p] += 1
                        else: RS[i, p, k] = True
            else:
                RG[i, 0] = 3.7       # no pooled history: mean slate size 4.7 minus our offer, all generic
        self.ts = (ts - t0) / HOUR; self.act = act; self.rowid = rowid; self.valid = valid; self.exists = exists
        self.init = dict(npsh=npsh, lost=lost, nclk=nclk, nshow=nshow, since=since, tl=tl, lastk=lastk, tul=tul, NN=NN, npool=npool, npc=npc)
        self.tfreeze = np.float32((M.get('tmax', t0) - t0) / HOUR)
        self.gw, self.gf, self.lg = gw, gf, lg; self.vf = vf; self.tprev = (tprev - t0) / HOUR; self.RS = RS; self.RG = RG; self.nP = nP
        rng = np.random.default_rng(seed)
        self.r_slate = rng.random((S, N, Un)); self.r_click = rng.random((S, N, Un)).astype(f32)
        # mode-2 item per row: most-clicked valid past click (frozen state), tie -> most recent
        sc = np.where(valid & (nclk > 0)[:, None, :], (nclk.astype(float) + (tl.astype(float) + 1e5) / 1e7)[:, None, :], -1.0)
        self.ship = np.where(sc.max(2) > 0, sc.argmax(2), -1)

    # ---- state helpers -------------------------------------------------------------------------------------------
    def _state0(self, N):
        I = self.init; rp = lambda x: np.repeat(x[None], N, 0)
        return dict(npsh=rp(I['npsh']), lost=rp(I['lost']), nclk=rp(I['nclk']), nshow=rp(I['nshow']), since=rp(I['since']), tl=rp(I['tl']), lastk=rp(I['lastk']),
                    tul=rp(I['tul']), NN=rp(I['NN']), npool=rp(I['npool']), npc=rp(I['npc']))

    def _util(self, st, s):
        """exp(item utility) (N,Un,K) + pieces needed for the no-click utility."""
        f32 = np.float32; now = self.ts[:, s].astype(f32); K = self.K
        ar = np.arange(K)[None, None, :]
        is_last = (ar == st['lastk'][:, :, None]); nmax = st['nclk'].max(2, keepdims=True)
        dti = np.clip(now[None, :, None] - st['tl'], 0, 720); dtu = np.clip(now[None] - st['tul'], 0, 720) * (st['NN'] > 0)
        v = np.zeros(st['nclk'].shape, f32)
        for b, col in zip(self.M['bi'].astype(f32), item_cols(st['nclk'], st['nshow'], st['since'], dti, is_last, nmax,
                                                               st['NN'][:, :, None], dtu[:, :, None], self.gw[None], self.gf[None], self.lg[None],
                                                               np.clip(now[None, :, None] - self.vf[None], 0, 1e4),
                                                               np.clip(now - self.tprev[:, s], 0, 720).astype(f32)[None, :, None],
                                                               np.clip(now - self.tfreeze, 0, 720)[None, :, None],
                                                               st['npsh'] / np.maximum(st['npool'], 1)[:, :, None], st['lost'])):
            v += b * col
        return np.exp(v), is_last, dtu

    def _v0(self, st, dtu, size, ncl, lo):
        """No-click utility; size/ncl/lo are (N,Un,K) (one value per candidate offer) or (N,Un)."""
        e = (lambda x: x[..., None]) if size.ndim == 3 else (lambda x: x)
        hasu = (st['NN'] > 0).astype(np.float32); out = 0.0
        for b, col in zip(self.M['bn'].astype(np.float32), nc_cols(e(dtu), e(hasu), e(st['npool']), e(st['npc']), size, ncl, lo, e(st['NN']))):
            out = out + b * col
        return out

    def _update(self, st, s, on, kc, gen_click):
        """on (N,Un,K) items shown; kc (N,Un) clicked universe index (K = none); gen_click (N,Un) click on a generic item."""
        K = self.K; now = self.ts[:, s].astype(np.float32); A = self.act[:, s][None]
        ar = np.arange(K)[None, None, :]
        on = on & A[..., None]
        st['nshow'] += on; st['since'] += on
        hit = (ar == kc[..., None]) & on
        st['nclk'] += hit; st['since'][hit] = 0
        st['npsh'] += on; st['lost'] += on & ~hit & (hit.any(2) | (gen_click & A))[..., None]
        st['tl'] = np.where(hit, now[None, :, None], st['tl'])
        ic = hit.any(2); gen_click = gen_click & A & ~ic; anyc = ic | gen_click
        st['lastk'] = np.where(ic, kc, np.where(gen_click, -1, st['lastk']))
        st['tul'] = np.where(anyc, now[None], st['tul']); st['NN'] = st['NN'] + anyc
        st['npool'] = st['npool'] + A; st['npc'] = st['npc'] + anyc

    def run(self, fixed=None, delta=0.0, guard=None, obj='click', update=True):
        """fixed: (Un,S) int universe index to offer (-1 -> greedy). guard: (Un,S) index kept unless the greedy
        gain is >= delta. obj: 'click' = P(our item clicked), 'cond' = P(our item clicked | a click).
        Returns chosen (Un,S), pwin (Un,S), pclick (Un,S), score (Un,S,K) [objective], cond (Un,S,K)."""
        M = self.M; N, Un, S, K = self.N, self.Un, self.S, self.K; f32 = np.float32
        e_new = f32(M['e_new'] * self.gen_scale); st = self._state0(N); uu = np.arange(Un)
        chosen = np.full((Un, S), -1); pwin = np.zeros((Un, S)); pclick = np.zeros((Un, S))
        score = np.zeros((Un, S, K), f32); cond = np.zeros((Un, S, K), f32)
        for s in range(S):
            a = self.act[:, s]
            if not a.any(): break
            V = self.valid[:, s]
            pidx = np.minimum((self.r_slate[s] * self.nP[None]).astype(int), self.nP[None] - 1)   # (N,Un)
            m = self.RS[uu[None], pidx] & V[None]                                          # (N,Un,K) rival slate
            gc = self.RG[uu[None], pidx]                                                   # (N,Un) generic rival items
            ex, is_last, dtu = self._util(st, s)
            clicked = st['nclk'] > 0
            base = (m * ex).sum(2) + gc * e_new
            ncl0 = (m & clicked).sum(2).astype(f32); lo0 = (m & is_last).any(2); size0 = m.sum(2) + gc
            add = ~m                                                                       # the offer adds a new slate item
            e0 = np.exp(self._v0(st, dtu, size0[..., None] + add, ncl0[..., None] + (add & clicked), lo0[..., None] | (add & is_last)))
            tot = base[..., None] + add * ex
            p_o = ex / (tot + e0); p_cond = ex / tot
            okk = V & self.exists
            cd = np.where(okk, p_cond.mean(0), -1.0); cond[:, s] = cd
            sc = np.where(okk, p_o.mean(0), -1.0) if obj == 'click' else cd
            score[:, s] = sc
            ch = sc.argmax(1); has = sc[uu, ch] >= 0
            if guard is not None:
                g = guard[:, s]; gs = np.where(g >= 0, sc[uu, np.maximum(g, 0)], -1.0)
                ch = np.where((g >= 0) & (gs >= 0) & (sc[uu, ch] - gs < delta), g, ch)
            if fixed is not None:
                f = fixed[:, s]; ch = np.where((f >= 0) & (sc[uu, np.maximum(f, 0)] >= 0), f, ch)
            chosen[:, s] = np.where(a & has, ch, -1)
            pwin[:, s] = np.where(a, p_o.mean(0)[uu, ch], 0); pclick[:, s] = np.where(a, (1 - e0 / (tot + e0)).mean(0)[uu, ch], 0)
            # ---- sample the outcome with our offer on the slate, update the state
            on = m.copy(); on[:, uu[has], ch[has]] = True
            d = (on * ex).sum(2) + gc * e_new + e0[:, uu, ch]
            cum = np.cumsum(on * ex, 2) / d[..., None]
            r = self.r_click[s]
            kc = (cum < r[..., None]).sum(2)
            gen_click = (kc >= K) & (r < cum[..., -1] + gc * e_new / d)
            if update: self._update(st, s, on, kc, gen_click)
        return chosen, pwin, pclick, score, cond

    def replay(self, RM, RGc, RC, update='sim', N=None):
        """Predict on GIVEN slates (emulation diagnostics). RM (Un,S,K) bool slate mask, RGc (Un,S) number of slate items
        outside the universe, RC (Un,S) real click (universe index, K = generic item, -1 = none).
        update: 'sim' = sample clicks from the model (rollout), 'real' = use the real clicks (oracle fresh state),
        'none' = frozen state. Returns cond (Un,S,K) = P(item clicked | click), pclick (Un,S), pgen (Un,S)."""
        M = self.M; N = N or self.N; Un, S, K = self.Un, self.S, self.K; f32 = np.float32
        if update not in ('sim', 'clk'): N = 1
        e_new = f32(M['e_new'] * self.gen_scale); st = self._state0(N)
        cond = np.zeros((Un, S, K), f32); pclick = np.zeros((Un, S)); pgen = np.zeros((Un, S))
        for s in range(S):
            if not self.act[:, s].any(): break
            m = np.repeat(RM[None, :, s], N, 0); gc = RGc[None, :, s].astype(f32)
            ex, is_last, dtu = self._util(st, s)
            clicked = st['nclk'] > 0
            tot = (m * ex).sum(2) + gc * e_new
            e0 = np.exp(self._v0(st, dtu, m.sum(2) + gc, (m & clicked).sum(2).astype(f32), (m & is_last).any(2)))
            cond[:, s] = (m * ex / np.maximum(tot, 1e-9)[..., None]).mean(0); pclick[:, s] = (tot / (tot + e0)).mean(0)
            pgen[:, s] = (gc * e_new / np.maximum(tot, 1e-9)).mean(0)
            if update in ('sim', 'clk'):
                d = tot + e0; cum = np.cumsum(m * ex, 2) / d[..., None]; r = self.r_click[s][:N]
                kc = (cum < r[..., None]).sum(2); gen_click = (kc >= K) & (r < cum[..., -1] + gc * e_new / d)
                self._update(st, s, m if update == 'sim' else (m & (np.arange(K)[None, None] == kc[..., None])), kc, gen_click)
            elif update == 'expo':      # exposures and time move on, no simulated clicks
                self._update(st, s, m, np.full(m.shape[:2], K), np.zeros(m.shape[:2], bool))
            elif update == 'real':
                rc = RC[None, :, s]; self._update(st, s, m, np.where(rc >= 0, rc, K), rc == K)
        return cond, pclick, pgen

    def to_items(self, chosen, warm_rows_only=True):
        out = {}
        for i in range(self.Un):
            items = self.uni[i]
            for s in range(self.S):
                if self.act[i, s] and chosen[i, s] >= 0 and (self.ship[i, s] >= 0 or not warm_rows_only): out[self.rowid[i, s]] = items[chosen[i, s]]
        return out


def policy(sim, policy='greedy', delta=0.0, ncand=3, obj='click', update=True):
    """Returns chosen (Un,S) universe indices + diagnostics dict."""
    guard = sim.ship if delta > 0 else None
    if policy == 'ship':
        return sim.run(fixed=sim.ship)[0], {}
    g_ch, g_pw, g_pc, g_sc, g_cd = sim.run(delta=delta, guard=guard, obj=obj, update=update)
    if policy == 'greedy':
        return g_ch, dict(pwin=g_pw, pclick=g_pc, score=g_sc, cond=g_cd)
    # constant policies: candidates = top `ncand` items by mean greedy score over the user's rows + the mode-2 item
    msc = np.where(sim.act[:, :, None], np.maximum(g_sc, 0), 0).sum(1)
    order = np.argsort(-msc, 1)[:, :ncand]
    best_v = np.full(sim.Un, -1.0); best_ch = g_ch.copy(); vals = []
    cands = [order[:, c] for c in range(order.shape[1])] + [None]
    for c in cands:
        fx = np.repeat(c[:, None], sim.S, 1) if c is not None else sim.ship
        ch, pw, pc, _, _ = sim.run(fixed=fx)
        val = pw.sum(1); vals.append(val)
        if c is None: val = val + delta * sim.act.sum(1)      # the mode-2 policy gets the guard bonus
        upd = val > best_v; best_v = np.where(upd, val, best_v); best_ch[upd] = ch[upd]
    if policy == 'best':
        gv = g_pw.sum(1); upd = gv > best_v; best_ch[upd] = g_ch[upd]
    return best_ch, dict(pwin=g_pw, vals=vals)


def pick(feedback_events, catalog_validity, x_pred_rows, own_prev=None, policy_name='greedy', delta=0.0, N=32, seed=0,
         warm_only=True, verbose=False, **kw):
    t0 = time.time()
    ev = _events(feedback_events, own_prev)
    M, states = fit(ev, verbose=verbose, cv=catalog_validity)
    t1 = time.time()
    sim = Sim(M, states, catalog_validity, list(x_pred_rows), warm_only=warm_only, N=N, seed=seed, **kw)
    t2 = time.time()
    ch, _ = policy(sim, policy_name, delta=delta)
    out = sim.to_items(ch, warm_rows_only=warm_only)
    if verbose:
        print(f'rollout: fit {t1 - t0:.1f}s, build {t2 - t1:.1f}s, rollout {time.time() - t2:.1f}s, users {sim.Un}, S {sim.S}, K {sim.K}, rows {len(out)}')
    return out


def run_dir(data_dir, **kw):
    import json
    fb = [json.loads(l) for l in open(f'{data_dir}/feedback.jsonl')]
    cat = pd.read_csv(f'{data_dir}/catalog.csv'); cv = dict(zip(cat.itemID, zip(cat.valid_from, cat.valid_to)))
    xp = pd.read_csv(f'{data_dir}/x_pred.csv')
    return pick(fb, cv, list(xp[['rowid', 'user_id', 'timestamp']].itertuples(index=False, name=None)), **kw)


if __name__ == '__main__':
    import sys
    out = run_dir(sys.argv[1], verbose=True)
    print('picked rows', len(out))
