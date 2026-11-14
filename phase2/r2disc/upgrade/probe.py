# Upgrade A (tie_decay in shipped rule) and B (bagged clogit) vs current mode 4 on the emulation (te_T*.pkl from ../bestresp).
import sys, time, collections, numpy as np, pandas as pd
B = 'C:/Users/luka/AppData/Local/Temp/claude/aa3ac8f2a158dced/87e5f0f1-1cd6-4ef3-a3bb-0348b1bbf8d5/scratchpad/r2disc/bestresp/'
sys.path.insert(0, B)
import os; os.chdir(B)
import score
from core import build_train, finalize_G, add_global, clogit, utility, FEATS, DAY
S = 'C:/Users/luka/AppData/Local/Temp/claude/aa3ac8f2a158dced/87e5f0f1-1cd6-4ef3-a3bb-0348b1bbf8d5/scratchpad/'
R0 = 1736380800; rng = np.random.default_rng(5)
ev = pd.read_pickle(S + 'r2policy/ev.pkl')
j = pd.read_pickle(S + 'labels_r1/joined.pkl').drop_duplicates('rowid').set_index('rowid')
orig_shipped = score.shipped

def ship_td(d):
    s = (d.nclk + d.td / 100.0 + d.last_clk / 1e12).where(d.nclk > 0, -1)
    pk = d.loc[s.groupby(d.rowid).idxmax()].set_index('rowid')
    return pk[s.groupby(d.rowid).max() > -1]

def policy(te, e_new, tie):
    score.shipped = ship_td if tie else orig_shipped
    try:
        return score.decide(te, e_new, alpha=1.0, cand='all', delta=0.10), score.shipped(score.decide(te, e_new, ret_all=True))
    finally:
        score.shipped = orig_shipped

def est(x):
    x = x.copy(); x['io'] = x.item == x.index.map(j.ours_sf)
    add = x[(x.f_pool <= 0.5) & x.io & (x.nclk > 0)]; c = add.y.sum() / add.p.sum()
    x['est'] = np.where(x.on_slate == 1, x.y, c * x.p); return x, c

def cmp(a, b, name, T, out, NB=300):
    a, ca = est(a); b, cb = est(b)
    jj = a[['user', 'half', 'item', 'on_slate', 'y', 'est']].join(b[['item', 'on_slate', 'y', 'est']], rsuffix='_b', how='inner')
    jj['dl'] = jj.y - jj.y_b; jj['de'] = jj.est - jj.est_b
    both = (jj.on_slate == 1) & (jj.on_slate_b == 1) & (jj.item != jj.item_b); jj['dh'] = np.where(both, jj.dl, 0); jj['nb'] = both
    r = dict(T=T, pol=name, differ=(jj.item != jj.item_b).mean() * 100, cfac=ca, LB=jj.y.mean() * 100)
    for h, m in [('all', slice(None)), ('h0', jj.half == 0), ('h1', jj.half == 1)]:
        x = jj[m]; g = x.groupby('user')[['dl', 'dh', 'nb', 'de']].sum(); g['n'] = x.groupby('user').size(); g = g.values
        bs = np.array([(lambda s: (s[0] / s[4], s[1] / max(s[2], 1), s[3] / s[4]))(g[rng.integers(0, len(g), len(g))].sum(0)) for _ in range(NB)]).std(0) * 100
        nb = int(x.nb.sum())
        r.update({f'dLB_{h}': x.dl.mean() * 100, f'seLB_{h}': bs[0], f'h2h_n_{h}': nb, f'h2h_{h}': x.dl[x.nb].mean() * 100 if nb else 0,
                  f'seh_{h}': bs[1], f'dEST_{h}': x.de.mean() * 100, f'seE_{h}': bs[2]})
    out.append(r); print({k: (round(v, 2) if isinstance(v, float) else v) for k, v in r.items()}, flush=True)

out = []
K = int(os.environ.get('K', 5))
for Td in sys.argv[1:]:
    T = R0 + int(float(Td) * DAY)
    te = pd.read_pickle(f'te_T{Td}.pkl'); meta = pd.read_pickle(f'meta_T{Td}.pkl')
    # decayed click recency per (user, item) as of T
    td = {}
    for u, E in ev.items():
        cl = [e[2] for e in E if e[0] < T and e[2] is not None]; n = len(cl); dd = collections.defaultdict(float)
        for k, c in enumerate(cl): dd[c] += 0.95 ** (n - 1 - k)
        td[u] = dd
    te['td'] = [td.get(u, {}).get(i, 0.0) for u, i in zip(te.user.values, te.item.values)]
    base, sh = policy(te, meta['e_new'], False)
    A, shA = policy(te, meta['e_new'], True)
    cmp(shA, sh, 'mode2: shipped tie_decay vs shipped', Td, out)
    cmp(A, base, 'A: mode4 tie_decay vs mode4', Td, out)
    if K > 0:
        t0 = time.time()
        tr, G = build_train(ev, R0, T); G = finalize_G(G); tr = add_global(tr, G, loo=True)
        Xtr = tr[FEATS].values.astype(float); ytr = tr.y.values.astype(float); etr = tr.eid.values
        users = tr.user.values; uu, inv = np.unique(users, return_inverse=True)
        order = np.argsort(inv, kind='stable'); bnd = np.r_[0, np.cumsum(np.bincount(inv))]
        Xte = te[FEATS].values.astype(float); vs_te = []; vs_tr = []
        for k in range(K):
            r2 = np.random.default_rng(100 + k); su = r2.integers(0, len(uu), len(uu))
            idx = np.concatenate([order[bnd[s]:bnd[s + 1]] for s in su])
            copy = np.repeat(np.arange(len(su)), [bnd[s + 1] - bnd[s] for s in su])
            m = clogit(Xtr[idx], ytr[idx], etr[idx] * 0 + (etr[idx].astype(np.int64) + copy.astype(np.int64) * (etr.max() + 1)))
            vs_te.append(utility(Xte, m)); vs_tr.append(utility(Xtr, m))
        vtr = np.mean(vs_tr, 0); e_new = float(np.exp(vtr[tr.never.values == 1]).mean())
        teB = te.assign(v=np.mean(vs_te, 0))
        Bp, _ = policy(teB, e_new, False)
        print('bag fit s', round(time.time() - t0, 1), 'e_new', round(e_new, 4), 'vs', round(meta['e_new'], 4))
        cmp(Bp, base, f'B: mode4 bagged K={K} vs mode4', Td, out)
        AB, _ = policy(teB, e_new, True)
        cmp(AB, base, f'A+B vs mode4', Td, out)
pd.to_pickle(out, f'C:/Users/luka/AppData/Local/Temp/claude/aa3ac8f2a158dced/87e5f0f1-1cd6-4ef3-a3bb-0348b1bbf8d5/scratchpad/r2disc/upgrade/probe_{"_".join(sys.argv[1:])}.pkl')
