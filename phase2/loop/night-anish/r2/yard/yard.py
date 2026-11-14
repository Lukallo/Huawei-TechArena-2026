# Honest real-round yardstick ("CF-slate estimator").
# Value of offering item i on a clicked test row with real pooled slate S and click c:
#   i in S  -> 1[c == i]                    (exact: offering an item already shown leaves the slate unchanged)
#   i not in S -> q = e_i / (e_i + sum_{j in S} e_j)   (logit: with Gumbel utilities the max over S is independent of
#                which item won, so P(new item beats the realised winner) = this share, whatever c was)
# e = exp(utility) from a conditional logit over pooled-slate items (bestresp's 20 history features, computable at
# x_pred time), fitted on round-1 pooled clicked events strictly before day T, features as of each event's day start
# (lag=0) or of the previous day start (lag=1, mimics the 0-2 day staleness of test rows).
import sys, collections, math, numpy as np, pandas as pd
H = '/tmp/claude-0/-home-user-Huawei-TechArena-2026/df415ef6-6351-5860-b11f-f13f5ec17ca9/scratchpad/night-anish/phase2/loop/night-anish/r0/harness/'
sys.path.insert(0, H); import bestresp_r3 as br
R0 = 1736380800; DAY = 86400
ev = pd.read_pickle(H + 'ev.pkl')
cat = pd.read_parquet('/tmp/claude-0/-home-user-Huawei-TechArena-2026/df415ef6-6351-5860-b11f-f13f5ec17ca9/scratchpad/data/r1in/catalog.parquet', columns=['itemID', 'valid_from', 'valid_to'])
cv = dict(zip(cat.itemID, zip(cat.valid_from, cat.valid_to)))


class Yard:
    def __init__(self, Td, lag=0):
        T = R0 + int(Td * DAY); self.T = T
        # global counters per day (pooled events), for G as of a cutoff
        gday = collections.defaultdict(lambda: [collections.Counter() for _ in range(4)])
        rows = []; eid = 0; states = {}; test = []
        snaps_needed = lag
        for u, E in ev.items():
            us = br.UState(); hist = []      # hist: list of (ts, sl, c, pooled, ours) < T
            for (ts, sl, c, r1, rowid, ours) in E:
                if ts < T: hist.append((ts, sl, c, r1, ours))
                elif r1 and c is not None: test.append((rowid, u, ts, frozenset(sl), c, ours))
            # pass over history: training rows (pooled clicked), state as of day start - lag days
            dstarts = sorted(set(((h[0] // DAY) - lag) * DAY for h in hist if h[3]))
            k = 0; seen = set()
            byday = collections.defaultdict(list)
            for h in hist:
                if h[3]: byday[h[0] // DAY].append(h)
            for dd in sorted(byday):
                cut = (dd - lag) * DAY
                while k < len(hist) and hist[k][0] < cut:
                    h = hist[k]; us.update(h[0], h[1], h[2], h[3], h[4]); k += 1
                # first-ever-show flags as of cut (for fsh/fcl) not needed at train level beyond _global's 'first'
                for (ts, sl, c, pooled, ours) in byday[dd]:
                    for it in sl:
                        G = gday[dd]; G[0][it] += 1; G[1][it] += (c == it)
                        if it not in us.st: G[2][it] += 1; G[3][it] += (c == it)
                    if c is not None:
                        for it, f in zip(sl, br.item_feats(us, sl, ts)):
                            rows.append((eid, it, int(c == it), int(it not in us.st), dd) + f)
                        eid += 1
            while k < len(hist):
                h = hist[k]; us.update(h[0], h[1], h[2], h[3], h[4]); k += 1
            states[u] = us
        self.states = states
        tr = pd.DataFrame(rows, columns=['eid', 'item', 'y', 'first', 'day'] + br.RAW)
        # global features as of the day start of each training event (cumulative over earlier days, no leak)
        days = sorted(gday); self.days = days
        def cum(upto):
            g = [collections.Counter() for _ in range(4)]
            for dd in days:
                if dd < upto:
                    for a, b in zip(g, gday[dd]): a.update(b)
            gs, gc, fs, fc = g
            return dict(gsh=gs, gcl=gc, fsh=fs, fcl=fc, mg=sum(gc.values()) / max(sum(gs.values()), 1),
                        mf=sum(fc.values()) / max(sum(fs.values()), 1))
        parts = []
        for dd, sub in tr.groupby('day'):
            G = cum(dd - lag)
            if sum(G['gsh'].values()) == 0: G = cum(dd + 1); sub = br._global(sub.copy(), G, loo=True)  # day 0: same-day LOO
            else: sub = br._global(sub.copy(), G, loo=False)
            parts.append(sub)
        tr = pd.concat(parts).sort_values(['eid']).reset_index(drop=True)
        self.w, self.mu, self.sd = br._clogit(tr[br.FEATS].values.astype(float), tr.y.values.astype(float), tr.eid.values)
        self.Gt = cum(T // DAY + 1)  # all pooled events < T
        self.ntrain = eid
        self.test = pd.DataFrame(test, columns='rowid u ts slate click our_r1'.split())
        # cache slate utilities
        self.cache = {}
        sums = []
        for r in self.test.itertuples():
            e = self.e(r.u, list(r.slate), r.ts); sums.append(e.sum()); self.cache[r.rowid] = dict(zip(r.slate, e))
        self.test['Esum'] = sums

    def e(self, u, items, ts):
        us = self.states.get(u) or br.UState()
        df = pd.DataFrame([(it, 0, 0) + f for it, f in zip(items, br.item_feats(us, items, ts))],
                          columns=['item', 'y', 'first'] + br.RAW)
        df = br._global(df, self.Gt, loo=False)
        return np.exp(((df[br.FEATS].values.astype(float) - self.mu) / self.sd) @ self.w)

    def value(self, picks):
        """picks: dict rowid -> item. returns (value array, on-slate array, q array) aligned with self.test; nan if no pick"""
        need = collections.defaultdict(list)
        for r in self.test.itertuples():
            i = picks.get(r.rowid)
            if i is not None and i not in r.slate: need[(r.u, r.ts)].append((r.rowid, i))
        q = {}
        for (u, ts), lst in need.items():
            ee = self.e(u, [i for _, i in lst], ts)
            for (rid, _), x in zip(lst, ee): q[rid] = x
        V = []; ON = []
        for r in self.test.itertuples():
            i = picks.get(r.rowid)
            if i is None: V.append(np.nan); ON.append(False); continue
            if i in r.slate: V.append(float(i == r.click)); ON.append(True)
            else: x = q[r.rowid]; V.append(x / (x + r.Esum)); ON.append(False)
        return np.array(V), np.array(ON)

    def pred_on(self, rowid, item):
        """model P(item wins | slate) for an item already on the slate"""
        r = self.cache[rowid]; return r[item] / sum(r.values())
