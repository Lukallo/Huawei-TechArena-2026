# Jotaro r6 frame 1: warm_early_h 36 at the round-1 real start. See PREREG.md. Output -> j1.out
import numpy as np, pandas as pd, hashlib, time
T0 = time.time(); DAY = 86400
ev = pd.read_pickle('C:/ta/night-adarsh/phase2/loop/night-adarsh/r0/robin/ev.pkl')
cat = pd.read_parquet('C:/ta/data/r1in/catalog.parquet', columns=['itemID', 'valid_from', 'valid_to'])
vf = dict(zip(cat.itemID, cat.valid_from)); vt = dict(zip(cat.itemID, cat.valid_to))
xp = pd.read_parquet('C:/ta/data/r1in/x_pred.parquet', columns=['timestamp'])
t_early = float(xp.timestamp.min()) + 36 * 3600
print('x_pred min', xp.timestamp.min(), 't_early', t_early, '(window start 1736380800)')

def state(E):   # Zoro z1 state, era split dropped (one m)
    cnt, lastc, since, miss = {}, {}, {}, {}
    for j, (t, ds, cc) in enumerate(E):
        for ci in set(ds):
            if ci != cc:
                miss[ci] = miss.get(ci, 0) + 1
                if ci in lastc: since[ci] = since.get(ci, 0) + 1
        if cc is not None:
            cnt[cc] = cnt.get(cc, 0) + 1; lastc[cc] = j; since[cc] = 0
    return cnt, lastc, since, miss

def pick(st, t, m, d=0.1):
    cnt, lastc, since, miss = st
    val = [ci for ci in cnt if ci in vf and vf[ci] <= t < vt[ci]]
    if not val: return None, 0
    def sc(ci):
        num = cnt[ci] - m * miss.get(ci, 0)
        return ((num / (1 + d * since.get(ci, 0))) if num > 0 else num, lastc[ci])
    return max(val, key=sc), sum(miss.get(ci, 0) for ci in val)

rows = []
for u, E in ev.items():
    H = [(t, s, c) for (t, s, c, r1, rid, o) in E if not r1]
    T = [(t, s, c) for (t, s, c, r1, rid, o) in E if r1]
    if not T: continue
    st = state(H) if H else None
    # leave-one-out user-item counts over round-1 events (evaluation only)
    uc, us = {}, {}
    for t, s, c in T:
        for ci in set(s): us[ci] = us.get(ci, 0) + 1
        if c is not None: uc[c] = uc.get(c, 0) + 1
    for t, s, c in T:
        a = b = None; nm = 0; ncl = 0
        if st is not None and st[0]:
            a, nm = pick(st, t, 0.1); b, _ = pick(st, t, 0.2); ncl = sum(st[0].values())
        rows.append((u, t, s, c, a, b, nm, len(H), ncl, uc, us))
print('rows', len(rows), round(time.time() - T0), 's', flush=True)

def ins(p, s, c, uc, us):
    if p is None or c is None: return 0.0
    if p in s: return float(p == c)
    cc = uc.get(p, 0); ss = us.get(p, 0)      # p off this slate -> this event not in its counts
    return (cc + 0.5) / (ss + 2)

U = np.array([r[0] for r in rows]); ts = np.array([r[1] for r in rows], float)
early = ts < t_early; clk = np.array([r[3] is not None for r in rows])
warm = np.array([r[4] is not None for r in rows]); nm = np.array([r[6] for r in rows])
nh = np.array([r[7] for r in rows]); ncl = np.array([r[8] for r in rows])
chg = np.array([r[4] != r[5] for r in rows]) & early     # ON uses m 0.2 only on early rows
lbA = np.array([float(r[4] is not None and r[4] == r[3]) for r in rows]); lbB = np.array([float(r[5] is not None and r[5] == r[3]) for r in rows])
inA = np.array([ins(r[4], r[2], r[3], r[9], r[10]) for r in rows]); inB = np.array([ins(r[5], r[2], r[3], r[9], r[10]) for r in rows])
onA = np.array([r[4] is not None and r[4] in r[2] for r in rows]); onB = np.array([r[5] is not None and r[5] in r[2] for r in rows])
dlb = np.where(chg, lbB - lbA, 0); dins = np.where(chg, inB - inA, 0)
ui = pd.factorize(U)[0]; NU = ui.max() + 1
half = np.array([int(hashlib.md5(u.encode()).hexdigest(), 16) % 2 for u in U])

def boot(x, den, msk=None, B=300):
    g = np.bincount(ui, weights=x, minlength=NU); rng = np.random.default_rng(0)
    if msk is not None:
        k = np.zeros(NU, bool); k[ui[msk]] = True; g = g[k]
    n = len(g); return np.std([g[rng.integers(0, n, n)].sum() / den for _ in range(B)]) * 100

def line(name, x, den_mask):
    den = den_mask.sum(); s = f'{name}: {x[den_mask].sum() / den * 100:+.3f} ({boot(np.where(den_mask, x, 0), den):.3f})'
    for h in (0, 1):
        mh = den_mask & (half == h); s += f'  h{h} {x[mh].sum() / mh.sum() * 100:+.3f} ({boot(np.where(mh, x, 0), mh.sum(), mh):.3f})'
    print(s, '  n', den, flush=True)

ew = early & warm
print(f'rows early {early.sum()}, warm {warm.sum()}, early warm {ew.sum()}, early warm clicked {(ew & clk).sum()}')
print(f'early warm rows with any miss on a valid clicked item: {(ew & (nm > 0)).sum()} ({(ew & (nm > 0)).mean() / ew.mean() * 100:.1f} %)')
print(f'history events per user (early warm rows): median {np.median(nh[ew]):.0f}, mean {nh[ew].mean():.2f}; past clicks median {np.median(ncl[ew]):.0f}')
print(f'rows changed (ON vs OFF): {chg.sum()}, clicked {(chg & clk).sum()}; on-slate OFF {onA[chg].sum()} ON {onB[chg].sum()} of changed')
print(f'changed clicked rows: OFF wins {lbA[chg & clk].sum():.0f}, ON wins {lbB[chg & clk].sum():.0f}')
for nmx, msk in [('all clicked rows', clk), ('early clicked rows', early & clk)]:
    print('--', nmx); line(' LB (realised) ON-OFF', dlb, msk); line(' insertion ON-OFF', dins, msk)
print('-- all 75k rows, insertion (no-click rows 0; rough official-scale proxy x 1/click-rate)'); line(' insertion ON-OFF', dins, np.ones(len(rows), bool))
print('-- base levels early warm clicked: LB OFF %.2f ON %.2f; insertion OFF %.2f ON %.2f' % (
    lbA[ew & clk].mean() * 100, lbB[ew & clk].mean() * 100, inA[ew & clk].mean() * 100, inB[ew & clk].mean() * 100))
pd.to_pickle(dict(U=U, ts=ts, early=early, warm=warm, chg=chg, lbA=lbA, lbB=lbB, inA=inA, inB=inB, nm=nm, clk=clk), 'C:/ta/scratch/jotaro/j1_rows.pkl')
print('done', round(time.time() - T0), 's')
