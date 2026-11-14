def warm_pick(stats, w_miss=0.1, w_since=0.1):
    """Recommended round-3 warm rule (= gaps rule D = policy B(0.1,0.1) here).
    stats: {item: (clicks, shows, last_click_event_index, exposures_since_last_click)} for the user's past-clicked items
    that are VALID at the row time (caller filters by catalogue valid_from <= t < valid_to). shows counts every feedback
    event of the user that displayed the item, incl. events with no click; last_click_event_index = position of the user's
    last click on the item in the user's own time-ordered event list (any increasing index works: only order matters).
    Returns the item to offer, or None if stats is empty."""
    best, bkey = None, None
    for it, (c, s, last, since) in stats.items():
        if c <= 0: continue
        base = c - w_miss * (s - c)                      # miss = exposures without a click on it (incl. no-click rows)
        score = base / (1.0 + w_since * since) if base > 0 else base
        key = (round(score, 10), last)                   # tie -> most recent click
        if bkey is None or key > bkey: best, bkey = it, key
    return best

if __name__ == '__main__':   # self-check against the harness policy on bed b1 and b2_T2
    import pickle; from pol import policies
    R = pickle.load(open('rows.pkl', 'rb')); P = policies()['B(0.1,0.1)']
    for b in ('b1', 'b2_T2', 'b3_T2'):
        bad = sum(warm_pick({x[0]: (x[1], x[2], x[3], x[4]) for x in r['C']}) != P(r['C'])[0] for r in R[b])
        print(b, 'mismatches', bad, 'of', len(R[b]))
