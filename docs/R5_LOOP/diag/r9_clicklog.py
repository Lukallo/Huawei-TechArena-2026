# Discoverer round 9 (audit): is the pre-cutoff click log as complete at the eval cutoff (day 7) as at the training
# and validation cutoffs? The log is rebuilt from history columns + train clicks; clicks just before a cutoff c are
# revealed by the histories of events AFTER c. Training cutoffs have days of later train events; eval has only E.
import numpy as np
T = dict(np.load('data/train.npz')); E = dict(np.load('data/eval.npz')); meta = np.load('data/meta.npz')
NU, NI = int(meta['n_users']), int(meta['n_items']); DAY = 86400; T0 = 1737331200
for D in (T, E):
    D['r_ts'] = D['e_ts'][D['r_ev']]
    D['h_ev'] = np.repeat(np.arange(len(D['e_ts']), dtype=np.int64), np.diff(D['h_off']))
# sources: 0 = train click row, 1 = T history, 2 = E history; key = (user, item, minute)
def key(u, i, ts):
    return ((u.astype(np.int64) * NI + i) << 17) | (ts // 60 - (T0 - 40 * DAY) // 60)
m = T['r_click'] == 1
kc = np.unique(key(T['r_user'][m], T['r_item'][m], T['r_ts'][m]))
kt = key(T['e_user'][T['h_ev']], T['h_item'], T['h_ts']); evt_t = T['e_ts'][T['h_ev']]
ke = key(E['e_user'][E['h_ev']], E['h_item'], E['h_ts'])
allk = np.unique(np.r_[kc, kt, ke])
ts_all = ((allk & ((1 << 17) - 1)) + (T0 - 40 * DAY) // 60) * 60
in_c = np.isin(allk, kc); in_e = np.isin(allk, ke)
# latest event (T) whose history reveals each key
o = np.argsort(kt); kts, ets_s = kt[o], evt_t[o]
print(f'log {len(allk):,} clicks; in train click rows {in_c.mean():.3f}; T-hist {np.isin(allk, kt).mean():.3f}; E-hist {in_e.mean():.3f}')
for d in range(1, 8):
    c = T0 + d * DAY
    for w, nm in ((DAY, '1d'), (DAY / 4, '6h')):
        sel = (ts_all >= c - w) & (ts_all < c)
        n = sel.sum(); nc = (sel & in_c).sum()
        # clicks visible ONLY through a history (not a train click row)
        hist_only = sel & ~in_c
        # train events shown in the same window: proxy for activity
        nev = ((T['e_ts'] >= c - w) & (T['e_ts'] < c)).sum()
        ntrclk = ((T['r_ts'] >= c - w) & (T['r_ts'] < c) & (T['r_click'] == 1)).sum()
        print(f'cut day{d} [{nm}]: log clicks {n:8,}  from click rows {nc:8,}  history-only {hist_only.sum():8,} '
              f'({hist_only.sum() / max(n, 1):.3f})  train events {nev:7,}  log/train-click {n / max(ntrclk, 1):.3f}')
# for history-only clicks in [c-1d, c): how many are revealed by T events after c vs E events
for d in (3, 4, 6, 7):
    c = T0 + d * DAY
    sel = np.flatnonzero((ts_all >= c - DAY) & (ts_all < c) & ~in_c)
    # revealed by a T event with e_ts >= c ?
    p = np.searchsorted(kts, allk[sel]); p2 = np.searchsorted(kts, allk[sel], side='right')
    # max event time among T histories containing the key: use reduceat on sorted keys
    mx = np.full(len(sel), -1, np.int64)
    has = p2 > p
    # ets_s sorted by key, take max in [p, p2)
    cm = np.maximum.reduceat(ets_s, p[has]) if has.any() else None
    # reduceat goes to next start, fix by restricting: compute properly via loop-free trick
    lastk = np.r_[kts[1:] != kts[:-1], True]
    # build per-unique-key max event time
    uk, st = np.unique(kts, return_index=True)
    umx = np.maximum.reduceat(ets_s, st)
    q = np.searchsorted(uk, allk[sel]); ok = (q < len(uk)) & (uk[np.minimum(q, len(uk) - 1)] == allk[sel])
    mx[ok] = umx[q[ok]]
    byT_after = (mx >= c).mean(); byE = in_e[sel].mean()
    print(f'cut day{d}: history-only clicks in last day {len(sel):,}: seen in a T event >= c {byT_after:.3f}, in an E history {byE:.3f}')
