import pickle, collections, hashlib, numpy as np, pandas as pd, os
HERE = os.path.dirname(os.path.abspath(__file__))
DAY = 86400; PRE0 = 1736121600; R1_0 = 1736380800; R2_0 = 1736812800; R3_0 = 1737244800


def load():
    D = pickle.load(open(f'{HERE}/../comp/base.pkl', 'rb'))
    out = {}
    for r in (1, 2):
        d = D[r]; xp = d['xp'].copy()
        xp['has'] = xp['items'].map(lambda s: isinstance(s, list))
        xp['clk'] = xp.clicked.map(lambda c: isinstance(c, str))
        xp['day'] = (xp.timestamp - d['W'][0]) // DAY
        xp['half'] = xp.user_id.map(lambda u: int(hashlib.md5(u.encode()).hexdigest(), 16) % 2)
        FB = sorted([(e['user_id'], int(e['timestamp']), tuple(e['displayed_items']), e.get('clicked_item')) for e in d['FB']], key=lambda e: e[1])
        cat = d['cat']; CV = dict(zip(cat.itemID, zip(cat.valid_from, cat.valid_to)))
        out[r] = dict(xp=xp, FB=FB, cat=cat, CV=CV, W=d['W'])
    return out


def sh(i):
    return i[-6:] if isinstance(i, str) else str(i)


def boot_se(users, num, den, B=300, seed=0):
    uu, ui = np.unique(np.asarray(users), return_inverse=True); n = len(uu)
    W = np.random.default_rng(seed).multinomial(n, np.full(n, 1 / n), size=B).astype(float)
    a = np.bincount(ui, np.asarray(num, float), n); b = np.bincount(ui, np.asarray(den, float), n)
    return 100 * a.sum() / max(b.sum(), 1e-9), 100 * ((W @ a) / np.maximum(W @ b, 1e-9)).std()
