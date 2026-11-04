import sys, numpy as np
from sklearn.metrics import roc_auc_score as A
D = '/home/user/work/c3'
y = np.load(f'{D}/c3_y.npy').astype(int); p = np.load(f'{D}/c3_base.npy'); b = np.log(p / (1 - p)); dh = np.load(f'{D}/c3_delay_h.npy'); n = len(y); E = n // 10
z = lambda v: (v - v.mean()) / v.std()
G = np.round(np.arange(-0.3, 0.6001, 0.01), 3)
rng = np.random.default_rng(0); S = []
for _ in range(2):
    h = np.repeat(rng.random(E) < 0.5, 10); S += [h, ~h]
BK = {'SHORT[0,72)': dh < 72, 'LONG[72,96]': dh >= 72, '[0,24)': dh < 24, '[24,48)': (dh >= 24) & (dh < 48), '[48,72)': (dh >= 48) & (dh < 72)}
print('base AUC all', round(A(y, b), 5), {k: (int(m.sum() // 10), round(A(y[m], b[m]), 4)) for k, m in BK.items()})
for nm, f in [a.split('=') for a in sys.argv[1:]]:
    x = z(np.load(f).astype(np.float64).ravel()); assert len(x) == n
    res = {k: [] for k in BK}; res2 = {k: [] for k in BK}; gs = []
    for tr in S:
        te = ~tr; g = max(G, key=lambda v: A(y[tr], (b + v * x)[tr])); gs.append(float(g))
        for k, m in BK.items():
            mt = te & m; res[k].append(A(y[mt], (b + g * x)[mt]) - A(y[mt], b[mt]))
            g2 = max(G, key=lambda v: A(y[tr & m], (b + v * x)[tr & m])); res2[k].append(A(y[mt], (b + g2 * x)[mt]) - A(y[mt], b[mt]))
    print(f'\n{nm}: g (all-bucket, per train half) {gs}')
    for k in BK:
        d = np.array(res[k]) * 1e6; d2 = np.array(res2[k]) * 1e6
        print(f'  {k:12s} gain {d.mean():+8.1f} [{" ".join(f"{v:+.0f}" for v in d)}]e-6 | g refit in bucket {d2.mean():+8.1f} [{" ".join(f"{v:+.0f}" for v in d2)}]', flush=True)
