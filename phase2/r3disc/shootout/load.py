"""Build one event list (all rounds) + catalogues + our offers -> ev.pkl"""
import pandas as pd, numpy as np, pickle, hashlib, collections
H = 'C:/Users/luka/Documents/Huawei/'
R1_0, R2_0, R2_1 = 1736380800, 1736812800, 1737244800
DAY = 86400
if __name__ == '__main__':
    L = pd.read_csv(H + 'phase-2-round-2-labels.csv')
    L = L.sort_values(['timestamp', 'event_id'], kind='stable')
    ev = []
    for eid, g in L.groupby('event_id', sort=False):
        items = list(g.itemID.values); cl = g.itemID.values[g.clicked.values == 1]
        ev.append((g.user_id.values[0], int(g.timestamp.values[0]), eid, tuple(items), cl[0] if len(cl) else None))
    ev.sort(key=lambda e: (e[1], e[2]))
    print('events', len(ev), 'pre', sum(e[1] < R1_0 for e in ev), 'r1', sum(R1_0 <= e[1] < R2_0 for e in ev), 'r2', sum(e[1] >= R2_0 for e in ev))
    # cross-check vs feedback.jsonl round-2 input
    fb = pd.read_json(H + 'phase-2-round-2-input/feedback.jsonl', lines=True)
    print('fb', len(fb), 'clicks fb', fb.clicked_item.notna().sum(), 'clicks ev<R2', sum(e[4] is not None for e in ev if e[1] < R2_0))
    cat = {}
    for r in ['1', '2']:
        c = pd.read_parquet(H + f'phase-2-round-{r}-input/catalog.parquet')
        cat[r] = dict(zip(c.itemID, zip(c.valid_from, c.valid_to)))
    ours = {}
    for r, f in [('1', 'wt_data2/venue_data/round-1/r1_ours_submitted_model_r1sf.csv'), ('2', 'wt_data2/venue_data/round-2/r2_ours_submitted_model_r2ad.csv')]:
        x = pd.read_parquet(H + f'phase-2-round-{r}-input/x_pred.parquet'); o = pd.read_csv(H + f)
        m = x.merge(o, on='rowid')
        ours.update({(u, int(t)): i for u, t, i in zip(m.user_id, m.timestamp, m.itemID)})
    print('ours', len(ours), 'matched', sum((e[0], e[1]) in ours for e in ev))
    pickle.dump(dict(ev=ev, cat=cat, ours=ours), open('ev.pkl', 'wb'))
