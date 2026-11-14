"""Shared: per-row picks (m2, D, R1) for round-2 rows given a history cut. table(T) -> DataFrame of rows with day >= T.
T = 0: history = round-2 feedback (realised). T > 0: + round-2 events before day T (round-3 emulation)."""
import collections, numpy as np, pandas as pd
from common import *


def user_state(H):
    st = collections.defaultdict(dict); last_ev = {}; nev = collections.Counter()
    for u, ts, items, c in H:
        su = st[u]; last_ev[u] = ts; nev[u] += 1
        for i in items:
            s = su.get(i)
            if s is None: s = su[i] = [0, 0, 0, 0]          # n, shows, since, last click ts
            s[1] += 1
            if i == c: s[0] += 1; s[2] = 0; s[3] = ts
            else: s[2] += 1
    return st, last_ev, nev


def sc_m2(s): return (s[0], s[3])
def sc_D(s):
    b = s[0] - 0.1 * (s[1] - s[0])
    return (b / (1 + 0.1 * s[2]) if b > 0 else b, s[3])
def sc_R1(s): return ((s[0] + 1) / (s[1] + 14), s[0], s[3])
def sc_A(s): return (s[0] - 0.1 * (s[1] - s[0]), s[3])
RULES = {'m2': sc_m2, 'D': sc_D, 'R1': sc_R1, 'A': sc_A}


def table(d, T=0):
    xp = d['xp']; CV = d['CV']; W = d['W']; cut = W[0] + T * DAY
    H = d['FB'] if T == 0 else sorted(d['FB'] + [(u, int(t), tuple(s), c if isinstance(c, str) else None) for u, t, s, c in
                                                 zip(xp.user_id, xp.timestamp, xp['items'], xp.clicked) if t < cut], key=lambda e: e[1])
    st, last_ev, nev = user_state(H)
    rows = xp[xp.timestamp >= cut]
    out = []
    for r in rows.itertuples():
        su = st.get(r.user_id); t = r.timestamp
        rec = dict(rowid=r.rowid, user=r.user_id, t=t, day=r.day, half=r.half, clk=r.clk, n_slate=len(r.items), ours=r.ours, win_item=r.clicked if r.clk else None)
        if su is None:
            rec['seg'] = 'new'; out.append(rec); continue
        rec['stale_d'] = (cut - last_ev[r.user_id]) / DAY; rec['uev'] = nev[r.user_id]
        clicked = [i for i in su if su[i][0] > 0]
        rec['n_clicked_items'] = len(clicked)
        val = [i for i in clicked if i in CV and CV[i][0] <= t < CV[i][1]]
        val0 = [i for i in clicked if i in CV and CV[i][0] <= cut < CV[i][1]]
        rec['fav_all'] = max(clicked, key=lambda i: sc_m2(su[i])) if clicked else None
        rec['fav0'] = max(val0, key=lambda i: sc_m2(su[i])) if val0 else None
        rec['fav0_valid'] = rec['fav0'] in val if rec['fav0'] else False
        rec['fav_all_incat'] = rec['fav_all'] in CV if rec['fav_all'] else False
        if not val:
            rec['seg'] = 'cold'; rec['never_clicked'] = not clicked; out.append(rec); continue
        rec['seg'] = 'warm'; rec['n_valid'] = len(val)
        for nm, f in RULES.items():
            p = max(val, key=lambda i: f(su[i])); rec[nm] = p
            rec[nm + '_on'] = p in r.items; rec[nm + '_w'] = bool(r.clk and p == r.clicked)
        s = su[rec['m2']]; rec['m2_n'] = s[0]; rec['m2_since'] = s[2]; rec['m2_age'] = (cut - s[3]) / DAY; rec['m2_miss'] = s[1] - s[0]
        rec['ours_w'] = bool(r.clk and r.ours == r.clicked)
        out.append(rec)
    R = pd.DataFrame(out)
    for c in ('fav0_valid', 'fav_all_incat', 'never_clicked'):
        R[c] = R[c].fillna(False).astype(bool)
    for c in [k + s for k in RULES for s in ('_on', '_w')] + ['ours_w']:
        R[c] = R[c].fillna(False).astype(bool)
    return R, st
