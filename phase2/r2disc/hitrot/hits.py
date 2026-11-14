"""Hit rotation for weak-favourite users (numpy-free, pure python; runs after mode 4).

apply_hits(picks, feedback_events, catalog_validity, x_pred_rows, policy='rot', ...) -> {rowid: item}

  picks            : {rowid: item} from mode 4 (warm rows; rows missing = cold lane, e.g. lane A)
  feedback_events  : iterable of dicts user_id, timestamp, displayed_items, clicked_item (feedback.jsonl rows)
  catalog_validity : dict item -> (valid_from, valid_to)  (valid iff valid_from <= ts < valid_to)
  x_pred_rows      : iterable of (rowid, user_id, timestamp)
Returns a NEW dict = picks with the targeted rows overridden (only rows that get a hit are written).

Target segment (per row, at the row's time): 'nohist' = the user has no valid past click (brand-new users, never-
clicked, all clicked items expired); 'one' = the user's most-clicked valid past item has exactly ONE click.
DEFAULT segments=('nohist',): the 'one' segment did NOT beat mode 4 robustly in the emulation (see IDEAS.md).

Hit list (rebuilt from the feedback at predict time): pooled events (ts >= POOLED_FROM) with a click; an item's
"first exposure" = shown to a user who had never been shown it before. q_i = (first-exposure wins + A) /
(clicked first exposures + B); keep items with >= MIN_N clicked first exposures and q_i >= QMIN. need_hist=True
(default): count a first exposure only if the user had been shown something before (drops items whose first
exposures were new users' first rows, e.g. the old lane-A item 87e0d5).

Policies:
  'rot'   : per user, rows in time order; offer argmax_i q_i * R[m_i] over valid hits, m_i = times the user was shown i
            (feedback) + our own earlier offers of i this round. R = 1, .84, .76, .65 (flat after). With 2 hits this
            uses each ~3 times then settles on the best. Hits the user already clicked, or was shown >= SKIP_SHOWN
            times without a click, are not eligible.
  'gate'  : as 'rot' but only if q_i * R[m_i] >= BASE (warm 1-click rows) / BASE0 (no valid click); else keep pick.
  'one'   : best valid eligible hit by q on every targeted row (no rotation).
  'firstk': 'rot' only on the user's first K targeted rows; later rows keep the pick.
"""
import collections

POOLED_FROM = 1736380800
A, B, MIN_N, QMIN = 3.0, 20.0, 30, 0.20   # need_hist: count first exposures only for users already shown something
R = (1.0, 0.84, 0.76, 0.65)
SKIP_SHOWN = 3
BASE, BASE0, K = 0.22, 0.0, 2


def hit_scores(feedback_events, min_n=MIN_N, a=A, b=B, qmin=QMIN, need_hist=True):
    """returns (q dict for kept hits, per-user shown counts, per-user click counts, per-user click last ts)"""
    evs = sorted(((int(e['timestamp']), e['user_id'], e['displayed_items'], e.get('clicked_item') or None)
                  for e in feedback_events), key=lambda x: (x[1], x[0]))
    shown = collections.defaultdict(collections.Counter)
    clk = collections.defaultdict(collections.Counter)
    last = collections.defaultdict(dict)
    fsh = collections.Counter(); fcl = collections.Counter()
    for ts, u, sl, c in evs:
        su = shown[u]
        if ts >= POOLED_FROM and c is not None and (len(su) > 0 or not need_hist):
            for it in sl:
                if su[it] == 0:
                    fsh[it] += 1; fcl[it] += (it == c)
        for it in sl: su[it] += 1
        if c is not None: clk[u][c] += 1; last[u][c] = ts
    q = {it: (fcl[it] + a) / (fsh[it] + b) for it in fsh if fsh[it] >= min_n}
    q = {it: v for it, v in q.items() if v >= qmin}
    return q, shown, clk, last, (fsh, fcl)


def apply_hits(picks, feedback_events, catalog_validity, x_pred_rows, policy='rot', base=BASE, base0=BASE0, k=K,
               r=R, skip_shown=SKIP_SHOWN, segments=('nohist',), state=None, info=None):
    q, shown, clk, last, _ = state if state is not None else hit_scores(feedback_events)
    valid = lambda it, ts: (lambda v: v is not None and v[0] <= ts < v[1])(catalog_validity.get(it))
    out = dict(picks)
    if not q: return out
    hits = sorted(q, key=lambda i: -q[i])
    by_user = collections.defaultdict(list)
    for rowid, u, ts in x_pred_rows: by_user[u].append((int(ts), rowid))
    for u, rows in by_user.items():
        rows.sort()
        su = shown.get(u, {}); cu = clk.get(u, {})
        own = collections.Counter(); nk = 0
        for ts, rowid in rows:
            vc = [n for it, n in cu.items() if valid(it, ts)]
            top = max(vc) if vc else 0
            seg = 'nohist' if top == 0 else ('one' if top == 1 else None)
            if seg not in segments: continue
            el = [h for h in hits if valid(h, ts) and cu.get(h, 0) == 0 and su.get(h, 0) < skip_shown]
            if not el: continue
            if policy == 'one':
                ch = el[0]
            else:
                if policy == 'firstk' and nk >= k: continue
                val = lambda h: q[h] * r[min(su.get(h, 0) + own[h], len(r) - 1)]
                ch = max(el, key=val)
                if policy == 'gate' and val(ch) < (base if seg == 'one' else base0): continue
            nk += 1; own[ch] += 1; out[rowid] = ch
            if info is not None: info[rowid] = (seg, ch, su.get(ch, 0) + own[ch] - 1)   # (segment, hit, its display index for the user)
    return out


def describe(feedback_events, catalog_validity):
    q, *_ , (fsh, fcl) = hit_scores(feedback_events)
    return [(h, round(q[h], 3), fsh[h], fcl[h], catalog_validity.get(h)) for h in sorted(q, key=lambda i: -q[i])]
