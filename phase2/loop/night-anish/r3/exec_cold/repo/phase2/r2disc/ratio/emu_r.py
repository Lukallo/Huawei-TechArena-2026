# Emulation with a NO-CLICK outside option. Train: clogit on clicked pooled events < T (as mode 4) + click model
# (logistic) on ALL pooled events < T. Test: ALL round-1 rows >= T (clicked or not), state frozen at T.
import sys, time, hashlib, collections, bisect, numpy as np, pandas as pd
B = 'C:/Users/luka/AppData/Local/Temp/claude/aa3ac8f2a158dced/87e5f0f1-1cd6-4ef3-a3bb-0348b1bbf8d5/scratchpad/'
sys.path.insert(0, B + 'r2disc/bestresp')
from core import *
I_ = 'C:/Users/luka/Documents/Huawei/phase-2-round-1-input/'
R0 = 1736380800
ev = pd.read_pickle(B + 'r2policy/ev.pkl')
cat = pd.read_csv(I_ + 'catalog.csv'); VF = dict(zip(cat.itemID, cat.valid_from)); VT = dict(zip(cat.itemID, cat.valid_to))
valid = lambda it, ts: VF.get(it, 9e18) <= ts < VT.get(it, 0)
SF = ['lhclk', 'noclk_ever', 'ctr_all', 'ctr_pool', 'lgap', 'n24', 'lfreeze']


class Agg:  # user-level counters as of the frozen state
    def __init__(s): s.nev = 0; s.nclk = 0; s.npe = 0; s.npc = 0; s.lastclk = None
    def upd(s, ts, c, pooled):
        s.nev += 1; s.npe += pooled
        if c is not None: s.nclk += 1; s.npc += pooled; s.lastclk = ts


def state_feats(a, ts, tss, k, tfreeze):
    h = (ts - a.lastclk) / 3600 if a.lastclk else 0.0
    gap = (ts - tss[k - 1]) / 3600 if k > 0 else 24 * 30
    n24 = k - bisect.bisect_left(tss, ts - DAY, 0, k)
    return (math.log1p(h), float(a.lastclk is None), (a.nclk + 1) / (a.nev + 3), (a.npc + 1) / (a.npe + 3),
            math.log1p(gap), math.log1p(n24), math.log1p(max(ts - tfreeze, 0) / 3600))


def build(events, t_lo, t_hi):
    rows = []; erows = []
    gsh = collections.Counter(); gcl = collections.Counter(); fsh = collections.Counter(); fcl = collections.Counter(); eid = 0
    for u, E in events.items():
        us = UState(); ag = Agg(); buf = []; cur = None; tss = [e[0] for e in E]
        for k, (ts, sl, c, pooled, rowid, ours) in enumerate(E):
            if ts >= t_hi: break
            dd = ts // DAY
            if dd != cur:
                for b in buf: us.update(*b); ag.upd(b[0], b[2], b[3])
                buf = []; cur = dd
            if pooled and ts >= t_lo:
                seen = set(i for b in buf for i in b[1]); sls = set(sl)
                firsts = [it not in us.st and it not in seen for it in sl]
                for it, fi in zip(sl, firsts):
                    gsh[it] += 1; gcl[it] += (c == it)
                    if fi: fsh[it] += 1; fcl[it] += (c == it)
                past = [it for it, d in us.st.items() if d[1] > 0 and it not in sls and valid(it, ts)]
                items = list(sl) + past
                for i, (it, f) in enumerate(zip(items, item_feats(us, items, ts))):
                    ins = i < len(sl)
                    rows.append((eid, it, int(c == it), int(firsts[i]) if ins else 0, int(ins)) + f)
                erows.append((eid, u, ts, int(c is not None), len(sl)) + state_feats(ag, ts, tss, k, dd * DAY))
                eid += 1
            buf.append((ts, sl, c, pooled, ours))
    df = pd.DataFrame(rows, columns=['eid', 'item', 'y', 'first', 'ins'] + RAW)
    er = pd.DataFrame(erows, columns=['eid', 'user', 'ts', 'clicked', 'n'] + SF)
    return df, er, dict(gsh=gsh, gcl=gcl, fsh=fsh, fcl=fcl)


def logit_fit(X, y, l2=1.0, it=30):
    mu = X.mean(0); sd = X.std(0) + 1e-9; Z = np.c_[np.ones(len(X)), (X - mu) / sd]; w = np.zeros(Z.shape[1])
    R = l2 * np.eye(Z.shape[1]); R[0, 0] = 0
    for _ in range(it):
        p = 1 / (1 + np.exp(-Z @ w)); H = (Z * (p * (1 - p))[:, None]).T @ Z + R
        st = np.linalg.solve(H, Z.T @ (y - p) - R @ w); w += st
        if np.abs(st).max() < 1e-8: break
    b = w[1:] / sd; return np.r_[w[0] - b @ mu, b]   # raw-scale [intercept, coefs]


CF = ['I', 'Iu', 'ln'] + SF
if __name__ == '__main__':
  for Td in [float(a) for a in sys.argv[1:]] or [4.0]:
    t0 = time.time(); T = R0 + int(Td * DAY)
    tr, er, G = build(ev, R0, T); G = finalize_G(G)
    tr = pd.concat([add_global(tr[tr.ins == 1].copy(), G, loo=True), add_global(tr[tr.ins == 0].copy(), G, loo=False)]).sort_index()
    ck = tr.eid.map(er.set_index('eid').clicked).values == 1
    m = (tr.ins.values == 1) & ck
    model = clogit(tr.loc[m, FEATS].values.astype(float), tr.y.values[m].astype(float), tr.eid.values[m])
    tr['v'] = utility(tr[FEATS].values.astype(float), model); tr['ev'] = np.exp(tr.v)
    e_new = float(tr.ev[(tr.never == 1) & m].mean())
    er = er.set_index('eid')
    er['I'] = np.log(tr[tr.ins == 1].groupby('eid').ev.sum())
    er['Iu'] = np.log(e_new + tr[tr.lnclk > 0].groupby('eid').ev.sum().reindex(er.index).fillna(0))
    er['ln'] = np.log(er.n)
    cw = logit_fit(er[CF].values.astype(float), er.clicked.values.astype(float))
    pc = 1 / (1 + np.exp(-(cw[0] + er[CF].values @ cw[1:])))
    print('T', Td, 'events', len(er), 'click rate %.3f' % er.clicked.mean(), 'fit s', round(time.time() - t0, 1))
    print('click model', dict(zip(['b0'] + CF, cw.round(3))))
    q = pd.qcut(pc, 10, duplicates='drop'); print('calib deciles pred/act:', ' '.join('%.2f/%.2f' % (a, b) for a, b in pd.DataFrame(dict(p=pc, y=er.clicked.values)).groupby(q, observed=True).mean().values))
    ll = lambda p: round(float(-np.mean(er.clicked * np.log(p) + (1 - er.clicked) * np.log(1 - p))), 4)
    for name, cols in [('no I', [c for c in CF if c != 'I']), ('I only', ['I']), ('I+ln', ['I', 'ln'])]:
        w2 = logit_fit(er[cols].values.astype(float), er.clicked.values.astype(float)); p2 = 1 / (1 + np.exp(-(w2[0] + er[cols].values @ w2[1:])))
        print('  logloss', name, ll(p2), dict(zip(['b0'] + cols, w2.round(3))) if len(cols) < 3 else '')
    print('  logloss full', ll(pc), ' base', ll(np.full(len(er), er.clicked.mean())))
    fe = {it: (G['fcl'][it] + 20 * G['mf']) / (G['fsh'][it] + 20) for it in G['fsh'] if G['fsh'][it] >= 100}
    hits = [it for it, _ in sorted(fe.items(), key=lambda x: -x[1])[:3]]
    lastday = collections.Counter(it for E in ev.values() for e in E if e[3] and T - DAY <= e[0] < T for it in e[1])
    cons = [it for it, _ in lastday.most_common(3)]
    # ---- test: all pooled rows >= T
    rows = []; srows = []; rrows = []
    for u, E in ev.items():
        us = UState(); ag = Agg(); tss = [e[0] for e in E]
        for e in E:
            if e[0] >= T: break
            us.update(e[0], e[1], e[2], e[3], e[5]); ag.upd(e[0], e[2], e[3])
        sbar = np.mean(us.pool_sizes) if us.pool_sizes else 4.7
        for k, (ts, sl, c, pooled, rowid, ours) in enumerate(E):
            if ts < T or not pooled: continue
            cands = [it for it in us.st if valid(it, ts)]
            if not any(us.st[it][1] > 0 for it in cands): continue      # warm rows only
            cands += [it for it in hits + cons if it not in us.st and valid(it, ts)]
            sls = set(sl)
            for it, f in zip(cands, item_feats(us, cands, ts)):
                d = us.st.get(it)
                rows.append((rowid, it, int(c == it), 0, int(it in sls), d[1] if d else 0, d[3] if d else 0, sbar) + f)
            for it, f in zip(sl, item_feats(us, sl, ts)):
                srows.append((rowid, it, 0, 0) + f)
            rrows.append((rowid, u, ts, int(c is not None), len(sl), ours) + state_feats(ag, ts, tss, k, T))
    te = add_global(pd.DataFrame(rows, columns=['rowid', 'item', 'y', 'first', 'on_slate', 'nclk', 'last_clk', 'sbar'] + RAW), G, loo=False)
    te['v'] = utility(te[FEATS].values.astype(float), model)
    sl = add_global(pd.DataFrame(srows, columns=['rowid', 'item', 'y', 'first'] + RAW), G, loo=False)
    sl['ev'] = np.exp(utility(sl[FEATS].values.astype(float), model))
    rr = pd.DataFrame(rrows, columns=['rowid', 'user', 'ts', 'clicked', 'n', 'ours'] + SF).set_index('rowid')
    rr['S_act'] = sl.groupby('rowid').ev.sum()
    rr['Su'] = e_new + (np.exp(te.v) * (te.nclk > 0)).groupby(te.rowid).sum()
    rr['half'] = rr.user.map(lambda u: int(hashlib.md5(u.encode()).hexdigest(), 16) % 2)
    keep = ['rowid', 'item', 'y', 'on_slate', 'nclk', 'last_clk', 'sbar', 'f_pool', 'v']
    pd.to_pickle(dict(te=te[keep], rr=rr, e_new=e_new, cw=cw, CF=CF, SF=SF), f'd_T{Td}.pkl')
    print('test rows', len(rr), 'clicked', int(rr.clicked.sum()), 'cand rows', len(te), 'time', round(time.time() - t0, 1))
