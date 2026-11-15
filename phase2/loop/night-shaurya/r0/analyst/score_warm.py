"""score_warm.py - warm-row scorer on the round-2 labels (and shared history code for the T=3/T=4 emulation).

USAGE (executors import it; run from anywhere):
    import sys; sys.path.insert(0, 'C:/ta/night-shaurya/phase2/loop/night-shaurya/r0/analyst')
    import score_warm as sw
    def my_pick(h, ts, valid):          # h: sw.UserHist (state BEFORE the round), ts: row time, valid(item, ts) -> bool
        ...                             # return an itemID (str) or None (None -> the row keeps missdecay's pick)
    res = sw.score(my_pick)             # DataFrame: rows select (days 1-3) / confirm (days 4-5) / pooled
    print(res.to_string())
    sw.total_realised(my_pick)          # full-round realised score (warm = my_pick, other rows = round-3 config)

  UserHist fields: h.events = [(ts, items_tuple, clicked_item_or_None), ...] sorted by time (all events before the
  round); h.stats = {item: [c, s, since, last_ts, last_j]} with c = clicks, s = events that displayed it (a click
  counts as a display), since = displays without a click after its last click, last_ts / last_j = time / event index
  of its last click (only items ever displayed are present; clicked items have c > 0).
  Built-in picks: sw.missdecay (round-3 rule, m=0.1, d=0.1), sw.mostclicked (mode 2, tie -> most recent).
  CLI: python score_warm.py            -> scores mostclicked vs missdecay and prints the 50.74 reproduction.
  Checked: missdecay picks == solution.py _precompute_reoffer+_r3_rules (r3 config) on 100 % of 29,271 warm rows;
  sw.total_realised(sw.missdecay)['total'] == 50.740 (Luka's number). Official-scale 55.19 is a model-based estimate
  (phase2/r3disc/official) and is NOT reproduced here; use realised / LB. Runtime ~10 s load, ~1 s per score().

DEFINITIONS (round-2 labels, C:/ta/data/labels/r2_labels.csv; history C:/ta/data/r2in/feedback_long.parquet):
  rows   = x_pred rows matched to a label event on (user_id, timestamp) (as score_round.py), clicked only;
  warm   = rows where missdecay has a pick (the user has >= 1 past click valid at the row time) -> the scored set;
  hit / LB / realised = pick == clicked item (an off-slate pick is a loss; for a replay this IS Luka's realised);
  on-slate = pick in the labelled (realised) slate; os_score = hits / on-slate rows;
  h2h = rows where both picks are on the realised slate and differ: hit-rate difference (new - missdecay);
  SE = user bootstrap (B=1000, seed 0) of the paired difference, within each split.
  Days: round-2 start 1736812800; day k = rows in [start+(k-1)d, start+k d). select = days 1-3, confirm = days 4-5.
"""
import os, sys, numpy as np, pandas as pd

R2IN = 'C:/ta/data/r2in'
LABELS = 'C:/ta/data/labels/r2_labels.csv'
R2RIV = 'C:/ta/data/labels/r2_ours_submitted_model_r2riv.csv'   # model path of the 50.74 replay (r2m4 identical)
R2_START = 1736812800
DAY = 86400


# ---------------------------------------------------------------- history
def load_events(path, t_cut=None):
    """feedback_long parquet -> {user: [(ts, items_tuple, clicked_or_None), ...]} sorted by ts (file order on ties).
    t_cut: keep events with ts < t_cut only."""
    f = pd.read_parquet(path)
    if t_cut is not None:
        f = f[f.timestamp < t_cut]
    f = f.reset_index(drop=True)
    eid = f.event_id.to_numpy(object)
    first = pd.Series(np.arange(len(f))).groupby(f.event_id.to_numpy()).transform('min').to_numpy()
    o = np.lexsort((np.arange(len(f)), first))
    f = f.iloc[o]
    ev = {}
    cur, items, click, u0, t0 = None, [], None, None, None
    for e, u, t, it, c in zip(f.event_id.to_numpy(object), f.user_id.to_numpy(object), f.timestamp.to_numpy(),
                              f.itemID.to_numpy(object), f.clicked.to_numpy()):
        if e != cur:
            if cur is not None:
                ev.setdefault(u0, []).append((int(t0), tuple(items), click))
            cur, items, click, u0, t0 = e, [], None, u, t
        if it not in items:
            items.append(it)
        if c == 1:
            click = it
    if cur is not None:
        ev.setdefault(u0, []).append((int(t0), tuple(items), click))
    for v in ev.values():
        v.sort(key=lambda x: x[0])
    return ev


class UserHist:
    __slots__ = ('events', 'stats')

    def __init__(self, events):
        self.events = events
        st = {}
        for j, (ts, items, c) in enumerate(events):
            ds = list(items)
            if c is not None and c not in ds:
                ds.append(c)
            for it in ds:
                d = st.get(it)
                if d is None:
                    d = st[it] = [0, 0, 0, 0, -1]
                d[1] += 1
                if d[0] > 0 and it != c:
                    d[2] += 1
            if c is not None:
                d = st[c]; d[0] += 1; d[2] = 0; d[3] = ts; d[4] = j
        self.stats = st


def build_hist(ev):
    return {u: UserHist(E) for u, E in ev.items()}


def load_catalog(path):
    c = pd.read_csv(path)
    W = dict(zip(c.itemID, zip(c.valid_from.astype(float), c.valid_to.astype(float))))

    def valid(it, ts):
        w = W.get(it)
        return w is not None and w[0] <= ts < w[1]
    return valid


# ---------------------------------------------------------------- built-in picks
def missdecay(h, ts, valid, m=0.1, d=0.1):
    best, bs = None, None
    for it, (c, s, since, lt, lj) in h.stats.items():
        if c <= 0 or not valid(it, ts):
            continue
        num = c - m * (s - c)
        sc = (num / (1.0 + d * since) if num > 0 else num, lj)
        if bs is None or sc > bs:
            best, bs = it, sc
    return best


def mostclicked(h, ts, valid):
    best, bs = None, None
    for it, (c, s, since, lt, lj) in h.stats.items():
        if c <= 0 or not valid(it, ts):
            continue
        sc = (c, lt, lj)
        if bs is None or sc > bs:
            best, bs = it, sc
    return best


# ---------------------------------------------------------------- round-2 data (cached)
_C = {}


def data():
    if 'rows' in _C:
        return _C
    lab = pd.read_csv(LABELS, dtype={'timestamp': np.int64})
    x = pd.read_parquet(f'{R2IN}/x_pred.parquet')
    sl = lab.groupby('event_id', sort=False).agg(user_id=('user_id', 'first'), timestamp=('timestamp', 'first'),
                                                 slate=('itemID', lambda s: frozenset(s)), clicked=('clicked', 'max'))
    ck = lab[lab.clicked == 1][['event_id', 'itemID']].rename(columns={'itemID': 'ci'})
    ev = sl.reset_index().merge(ck, on='event_id', how='left').merge(x, on=['user_id', 'timestamp'], how='inner')
    rows = ev[ev.clicked == 1].reset_index(drop=True)
    rows['day'] = (rows.timestamp - R2_START) // DAY + 1
    _C['rows'] = rows
    _C['n_matched'] = len(ev)
    _C['hist'] = build_hist(load_events(f'{R2IN}/feedback_long.parquet'))
    _C['valid'] = load_catalog(f'{R2IN}/catalog.csv')
    H, V = _C['hist'], _C['valid']
    ref = [missdecay(H[u], t, V) if u in H else None for u, t in zip(rows.user_id, rows.timestamp)]
    rows['ref'] = ref
    _C['warm'] = rows[rows.ref.notna()].reset_index(drop=True)
    return _C


def picks(pick_fn, df=None):
    D = data(); df = D['warm'] if df is None else df
    H, V = D['hist'], D['valid']
    out = [pick_fn(H[u], t, V) for u, t in zip(df.user_id, df.timestamp)]
    return [r if p is None else p for p, r in zip(out, df.ref)]


def _boot(df, cols, B, seed=0):
    g = df.groupby('user_id')[cols].sum().to_numpy(float)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(g), (B, len(g)))
    return g, idx


def compare(df, pk, B=1000):
    """df: warm rows (with ci, slate, ref, user_id); pk: list of picks. Returns dict of metrics."""
    y = np.array([p == c for p, c in zip(pk, df.ci)], float)
    yr = np.array([p == c for p, c in zip(df.ref, df.ci)], float)
    on = np.array([p in s for p, s in zip(pk, df.slate)], float)
    onr = np.array([p in s for p, s in zip(df.ref, df.slate)], float)
    diff = np.array([p != r for p, r in zip(pk, df.ref)], float)
    both = on * onr * diff
    t = pd.DataFrame({'user_id': df.user_id.values, 'd': y - yr, 'n': 1.0, 'dh': both * (y - yr), 'nb': both})
    g = t.groupby('user_id')[['d', 'n', 'dh', 'nb']].sum().to_numpy(float)
    idx = np.random.default_rng(0).integers(0, len(g), (B, len(g)))
    S = g[idx].sum(1)
    se = (S[:, 0] / S[:, 1]).std() * 100
    seh = (S[:, 2] / np.maximum(S[:, 3], 1)).std() * 100
    nb = both.sum()
    return dict(rows=len(df), users=len(g), differ=diff.mean() * 100, onslate=on.mean() * 100,
                onslate_ref=onr.mean() * 100, os_score=y.sum() / max(on.sum(), 1) * 100, LB=y.mean() * 100,
                LB_ref=yr.mean() * 100, dLB=(y - yr).mean() * 100, seLB=se, z=((y - yr).mean() * 100 / se) if se > 0 else 0.0,
                h2h_n=int(nb), h2h_d=(both * (y - yr)).sum() / max(nb, 1) * 100, se_h2h=seh)


def score(pick_fn, B=1000):
    """pick_fn(h, ts, valid) -> item | None. Returns DataFrame with select / confirm / pooled rows."""
    D = data(); w = D['warm']
    pk = np.array(picks(pick_fn, w), object)
    out = {}
    for name, m in [('select d1-3', w.day <= 3), ('confirm d4-5', w.day >= 4), ('pooled', w.day > 0)]:
        m = m.to_numpy()
        out[name] = compare(w[m].reset_index(drop=True), list(pk[m]), B)
    return pd.DataFrame(out).T.round(3)


def prev_round_item(ts, valid, rank=[]):
    """new_user_item 'prev_round': most-clicked item of the last 5 days of feedback, valid at ts (down the top 50)."""
    D = data()
    if not rank:
        H = D['hist']
        tmax = max(e[0] for h in H.values() for e in h.events)
        lo = tmax - 5 * DAY
        pc = {}
        for h in H.values():
            for t, _, c in h.events:
                if c is not None and t >= lo:
                    pc[c] = pc.get(c, 0) + 1
        rank.extend(sorted(pc, key=lambda i: pc[i], reverse=True)[:50])
    for it in rank:
        if valid(it, ts):
            return it
    return None


def total_realised(warm_pick_fn=missdecay, other_csv=R2RIV):
    """Full-round realised score: warm rows -> warm_pick_fn (None -> missdecay), users with no event -> prev_round,
    the remaining 764 rows (known users, no valid past click) -> other_csv (r2riv = r2m4 model path).
    missdecay gives total 50.740 = warm 44.787 pts (29,271 rows, hit 51.92) + new 5.596 (3,899, 48.70) + known-cold 0.357
    (764, 15.84). With r2ad/r2alt for the known-cold rows it is 50.893 (their model path hits 22.64 there).
    Returns dict with the total and the parts."""
    D = data(); r = D['rows']; H, V = D['hist'], D['valid']
    oth = pd.read_csv(other_csv, dtype=str).set_index('rowid').itemID
    seg, pk = [], []
    for u, t, rid, ref in zip(r.user_id, r.timestamp, r.rowid.astype(str), r.ref):
        if ref is not None and ref == ref:
            p = warm_pick_fn(H[u], t, V); pk.append(ref if p is None else p); seg.append('warm')
        elif u not in H:
            pk.append(prev_round_item(t, V)); seg.append('new')
        else:
            pk.append(oth.get(rid)); seg.append('known_cold')
    y = np.array([p == c for p, c in zip(pk, r.ci)], float)
    seg = np.array(seg)
    res = dict(total=y.mean() * 100, n=len(y))
    for s in ['warm', 'new', 'known_cold']:
        res[f'{s}_n'] = int((seg == s).sum()); res[f'{s}_hit'] = y[seg == s].mean() * 100
        res[f'{s}_pts'] = y[seg == s].sum() / len(y) * 100
    return res


if __name__ == '__main__':
    pd.set_option('display.width', 250)
    D = data()
    print('x_pred rows matched', D['n_matched'], 'clicked', len(D['rows']), 'warm', len(D['warm']))
    print('missdecay total reproduction:', {k: round(v, 3) for k, v in total_realised(missdecay).items()})
    print('mostclicked total:', {k: round(v, 3) for k, v in total_realised(mostclicked).items()})
    print('mostclicked vs missdecay (warm rows):'); print(score(mostclicked).to_string())
    print('missdecay vs itself:'); print(score(missdecay).to_string())
