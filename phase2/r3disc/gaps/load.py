"""Common loader: builds cache.pkl with feedback events, round-2 events (slates + click), x_pred mapping, our offers."""
import os, json, pickle, hashlib, collections
import numpy as np, pandas as pd
HERE = os.path.dirname(os.path.abspath(__file__))
HU = 'C:/Users/luka/Documents/Huawei'
IN = f'{HU}/phase-2-round-2-input'
W0, W1 = 1736812800, 1737244800
R1_0 = 1736380800
DAY = 86400

def build():
    xp = pd.read_csv(f'{IN}/x_pred.csv', dtype=str); xp['timestamp'] = xp.timestamp.astype('int64')
    cat = pd.read_csv(f'{IN}/catalog.csv', dtype={'itemID': str})
    cat1 = pd.read_csv(f'{HU}/phase-2-round-1-input/catalog.csv', dtype={'itemID': str})
    FB = [json.loads(l) for l in open(f'{IN}/feedback.jsonl', encoding='utf-8')]
    FB = [(e['user_id'], int(e['timestamp']), tuple(e['displayed_items']), e.get('clicked_item')) for e in FB]
    FB.sort(key=lambda e: e[1])
    lab = pd.read_csv(f'{HU}/phase-2-round-2-labels.csv', dtype={'event_id': str, 'user_id': str, 'itemID': str})
    lab = lab[(lab.timestamp >= W0) & (lab.timestamp < W1)]
    g = lab.groupby('event_id', sort=False)
    EV = pd.DataFrame({'user_id': g.user_id.first(), 'timestamp': g.timestamp.first(), 'items': g.itemID.agg(tuple)})
    clk = lab[lab.clicked == 1].drop_duplicates('event_id').set_index('event_id').itemID
    EV['clicked'] = EV.index.map(clk)
    EV = EV.reset_index()
    ours = pd.read_csv(f'{HU}/wt_data2/venue_data/round-2/r2_ours_submitted_model_r2ad.csv', dtype=str)
    xp = xp.merge(ours, on='rowid', how='left').rename(columns={'itemID': 'ours'})
    dup = EV.duplicated(['user_id', 'timestamp'], keep=False).sum()
    R = xp.merge(EV, on=['user_id', 'timestamp'], how='left')
    print('rows', len(xp), 'merged', len(R), 'dup ev keys', dup, 'unmatched', R.event_id.isna().sum())
    R = R.sort_values(['timestamp', 'rowid']).reset_index(drop=True)
    R['ridx'] = R.groupby('user_id').cumcount()
    R['half'] = R.user_id.map(lambda u: int(hashlib.md5(u.encode()).hexdigest(), 16) % 2)
    pickle.dump(dict(R=R, FB=FB, cat=cat, cat1=cat1), open(f'{HERE}/cache.pkl', 'wb'))

def load():
    if not os.path.exists(f'{HERE}/cache.pkl'): build()
    return pickle.load(open(f'{HERE}/cache.pkl', 'rb'))

class Boot:
    def __init__(self, users, B=300, seed=0):
        self.uu, self.ui = np.unique(np.asarray(users), return_inverse=True)
        n = len(self.uu); self.W = np.random.default_rng(seed).multinomial(n, np.full(n, 1 / n), size=B).astype(float)
    def ratio(self, num, den):
        num = np.asarray(num, float); den = np.asarray(den, float)
        a = np.bincount(self.ui, num, len(self.uu)); b = np.bincount(self.ui, den, len(self.uu))
        return num.sum() / max(den.sum(), 1e-12) * 100, ((self.W @ a) / np.maximum(self.W @ b, 1e-12) * 100).std()
    def diff(self, n1, n2, den):
        return self.ratio(np.asarray(n1, float) - np.asarray(n2, float), den)

if __name__ == '__main__':
    build(); d = load(); R = d['R']
    print(R.dtypes); print(len(d['FB']), R.clicked.notna().sum(), R.ours.isna().sum())
    c = R[R.clicked.notna()]
    print('ours on slate', np.mean([o in s for o, s in zip(c.ours, c['items'])]), 'ours win', (c.ours == c.clicked).mean())
    print('slate size', R['items'].dropna().map(len).mean())
    print(d['cat'].describe()); print(d['cat'].valid_from.value_counts().head(8)); print(d['cat'].valid_to.value_counts().head(8))
