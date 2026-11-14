"""own_prev.json for the next round: {event_id: the item WE offered on that pooled event}.

python make_own_prev.py ROUND_INPUT_DIR ROUND_LABELS_CSV OURS_CSV OLD_OWN_PREV OUT_JSON
  ROUND_INPUT_DIR  the round's input folder (x_pred.csv: rowid,user_id,timestamp; round_config.json optional: window)
  ROUND_LABELS_CSV the round's labels, long format event_id,user_id,timestamp,itemID,clicked (may also hold earlier
                   feedback: only events matching an x_pred row by (user_id, timestamp) are used; .gz is fine)
  OURS_CSV         our submitted offers rowid,itemID (reproduced from the submitted zip)
  OLD_OWN_PREV     earlier own_prev.json to merge with (by event_id; '-' = none). New entries win on a clash.
  OUT_JSON         output, compact JSON (same format as own_prev.json), old entries first then x_pred row order.
Each x_pred row must map to ONE label event by (user_id, timestamp) (rare duplicate keys: paired in order, slate-
consistent); any unmapped / doubly-mapped row -> report and exit 1.
Also counts how often our item is on that event's labelled slate (info only).
"""
import sys, json
import pandas as pd


def map_rows(xp, lab, of):
    """x_pred rows -> label event_id by (user_id, timestamp), + our itemID. Returns (m, lab_in_window, slates, n_amb)."""
    lo, hi = xp.timestamp.min(), xp.timestamp.max()
    lab = lab[(lab.timestamp >= lo) & (lab.timestamp <= hi)]
    ev = lab.drop_duplicates('event_id')[['event_id', 'user_id', 'timestamp']]
    slates = lab.groupby('event_id').itemID.agg(set)
    # (user_id, timestamp) is unique for all but a handful of rows (round 1: one pair of rows, two events). Pair
    # such a group's rows (rowid order) with its events (event_id order), preferring a pairing that puts each of our
    # items on its event's slate. Unequal group sizes -> those rows stay unmapped.
    amb = ev[ev.duplicated(['user_id', 'timestamp'], keep=False)]
    ev1 = ev.drop_duplicates(['user_id', 'timestamp'], keep=False)
    m = xp.merge(ev1, on=['user_id', 'timestamp'], how='left', validate='many_to_one')
    m = m.merge(of, on='rowid', how='left', validate='one_to_one')
    n_amb = 0
    if len(amb):
        import itertools
        oi = dict(zip(of.rowid, of.itemID))
        for (u, t), g in amb.groupby(['user_id', 'timestamp']):
            rws = sorted(m.rowid[(m.user_id == u) & (m.timestamp == t)]); es = sorted(g.event_id)
            if len(rws) != len(es):
                continue
            perms = list(itertools.permutations(es))
            ok_p = [p for p in perms if all(oi.get(r) in slates.get(e, ()) for r, e in zip(rws, p))]
            for r, e in zip(rws, (ok_p or perms)[0]):
                m.loc[m.rowid == r, 'event_id'] = e; n_amb += 1
    return m, lab, slates, n_amb, len(ev)


def read_inputs(inp, labels, ours):
    xp = pd.read_csv(f'{inp}/x_pred.csv', dtype={'rowid': str, 'user_id': str})
    lab = pd.read_csv(labels, dtype={'event_id': str, 'user_id': str, 'itemID': str})
    of = pd.read_csv(ours, dtype={'rowid': str, 'itemID': str})
    return xp, lab, of


def main(inp, labels, ours, old, out):
    xp, lab, of = read_inputs(inp, labels, ours)
    m, lab, slates, n_amb, n_ev = map_rows(xp, lab, of)
    no_ev = int(m.event_id.isna().sum()); no_item = int(m.itemID.isna().sum())
    rep_ev = int(m.event_id.dropna().duplicated().sum())
    ok = m.dropna(subset=['event_id', 'itemID'])
    on_slate = sum(it in slates.get(e, ()) for e, it in zip(ok.event_id, ok.itemID))
    print(f'x_pred rows {len(xp)}, label events in window {n_ev} (rows paired inside ambiguous (user,ts) groups {n_amb}), '
          f'rows without a label event {no_ev}, rows without our item {no_item}, event matched twice {rep_ev}, '
          f'our item on the event slate {on_slate}/{len(ok)} (round 1: 8 events miss it in the labels too; info only)')
    new = dict(zip(ok.event_id, ok.itemID))
    base = {} if old == '-' else json.load(open(old))
    clash = sum(1 for k in new if k in base and base[k] != new[k]); overlap = sum(1 for k in new if k in base)
    res = dict(base); res.update(new)
    with open(out, 'w', encoding='utf-8') as fh:
        json.dump(res, fh, separators=(',', ':'))
    print(f'old {len(base)} + new {len(new)} (overlap {overlap}, differing {clash}) -> {len(res)} entries -> {out}')
    bad = no_ev or no_item or rep_ev
    if bad:
        print('!! not every row mapped cleanly (see counts above): check before shipping')
    return 1 if bad else 0


if __name__ == '__main__':
    if len(sys.argv) != 6:
        print(__doc__); sys.exit(2)
    sys.exit(main(*sys.argv[1:]))
