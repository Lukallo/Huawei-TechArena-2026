"""Candidate/feature builder. build(hist_events, hist_end, rows) -> per clicked row candidate table (valid items the user has seen)."""
import collections, numpy as np, pandas as pd
from load import *
FEATS = ['n', 'n_old', 'n_last', 'shows', 'miss', 'since', 'skips', 'blank', 'age_last', 'age_first', 'age_show', 'h2h_w', 'h2h_l',
         'is_mode', 'share', 'utot', 'uev', 'udist', 'gclk', 'gctr', 'rate', 'last_rank', 'n_small', 'n_big']


def user_table(ev, hist_end, last_round_start):
    st = {}
    for ts, items, c in ev:
        hasc = isinstance(c, str)
        for it in items:
            s = st.get(it)
            if s is None:
                s = st[it] = dict(n=0, n_old=0, n_last=0, shows=0, since=0, skips=0, blank=0, last=0, first=0, lastshow=0, n_small=0,
                                  n_big=0, beat=collections.Counter(), lost=collections.Counter())
            s['shows'] += 1; s['lastshow'] = ts
            if it == c:
                s['n'] += 1; s['last'] = ts; s['since'] = 0
                if not s['first']: s['first'] = ts
                s['n_last' if ts >= last_round_start else 'n_old'] += 1
                s['n_small' if len(items) <= 3 else 'n_big'] += 1
                for j in items:
                    if j != it: s['beat'][j] += 1
            else:
                s['since'] += 1
                if hasc: s['skips'] += 1; s['lost'][c] += 1
                else: s['blank'] += 1
    return st


def build(hist, hist_end, last_round_start, rows, CV, gclk, gshow, only_clicked=True):
    """hist: events (u, ts, items, c) sorted; rows: DataFrame with user_id,timestamp,items,clicked,half. Returns list of dict per row."""
    ue = collections.defaultdict(list)
    for u, ts, items, c in hist: ue[u].append((ts, items, c))
    cache = {}
    out = []
    for r in rows.itertuples():
        if only_clicked and not isinstance(r.clicked, str): continue
        u = r.user_id
        if u not in cache: cache[u] = user_table(ue.get(u, []), hist_end, last_round_start)
        st = cache[u]; t = r.timestamp
        cands = [i for i in st if i in CV and CV[i][0] <= t < CV[i][1]]
        past = [i for i in cands if st[i]['n'] > 0]
        mode = max(past, key=lambda i: (st[i]['n'], st[i]['last'])) if past else None
        utot = sum(st[i]['n'] for i in past)
        lr = {i: k for k, i in enumerate(sorted(past, key=lambda i: -st[i]['last']))}
        F = np.zeros((len(cands), len(FEATS)))
        for k, i in enumerate(cands):
            s = st[i]
            F[k] = [s['n'], s['n_old'], s['n_last'], s['shows'], s['shows'] - s['n'], s['since'], s['skips'], s['blank'],
                    (hist_end - s['last']) / DAY if s['n'] else 30, (hist_end - s['first']) / DAY if s['n'] else 30, (hist_end - s['lastshow']) / DAY,
                    s['beat'][mode] if mode else 0, s['lost'][mode] if mode else 0, int(i == mode), s['n'] / max(utot, 1), utot, len(ue.get(u, [])), len(past),
                    gclk.get(i, 0), gclk.get(i, 0) / max(gshow.get(i, 0), 1), s['n'] / s['shows'], lr.get(i, 9), s['n_small'], s['n_big']]
        out.append(dict(idx=r.Index, user=u, t=t, day=(t - hist_end) / DAY, half=r.half, slate=r.items, win=r.clicked, cands=cands, F=F, mode=mode,
                        seg='new' if not ue.get(u) else ('nopast' if not past else 'warm'), ours=getattr(r, 'ours', None)))
    return out


def evaluate(rowsets, pick, mask=None):
    """pick(row) -> item or None. on = on-slate share, win_on = exact win rate on slate, lb = wins / all rows (off-slate = loss)."""
    n = on = w = 0; wv = []; ov = []
    for k, r in enumerate(rowsets):
        if mask is not None and not mask[k]: wv.append(0); ov.append(0); continue
        it = pick(r); n += 1
        o = it in r['slate']; ww = it == r['win']
        on += o; w += ww; wv.append(int(ww)); ov.append(int(o))
    return dict(n=n, on=on / max(n, 1) * 100, win_on=w / max(on, 1) * 100, lb=w / max(n, 1) * 100, wv=np.array(wv), ov=np.array(ov))
