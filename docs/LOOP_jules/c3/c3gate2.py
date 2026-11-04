import sys, numpy as np
from sklearn.metrics import roc_auc_score as A
D = '/home/user/work/c3'; z = lambda v: (v - v.mean()) / v.std()
y = np.load(f'{D}/c3_y.npy').astype(int); p = np.load(f'{D}/c3_base.npy'); b = np.log(p / (1 - p)); dh = np.load(f'{D}/c3_delay_h.npy'); n = len(y); E = n // 10
ST = [z(np.load(f).astype(np.float64)) for f in (f'{D}/off_r102_c3.npy', f'{D}/off_w6b_c3.npy', f'{D}/f24c3/r101_f24_b14_va.npy')]
x = z(np.load(sys.argv[1]).astype(np.float64)); GS = np.round(np.arange(0, 1.201, 0.05), 3); G = np.round(np.arange(-0.2, 0.4001, 0.0025), 4)
rng = np.random.default_rng(0); S = []
for _ in range(2):
    h = np.repeat(rng.random(E) < 0.5, 10); S += [h, ~h]
BK = {'SHORT[0,72)': dh < 72, 'LONG[72,96]': dh >= 72, '[0,24)': dh < 24, '[24,48)': (dh >= 24) & (dh < 48), '[48,72)': (dh >= 48) & (dh < 72)}
res = {k: [] for k in BK}; gs = []
for tr in S:
    te = ~tr; w = [0.0] * 3
    for _ in range(2):
        for j in range(3): w[j] = max(GS, key=lambda v: A(y[tr], (b + sum((v if i == j else w[i]) * ST[i] for i in range(3)))[tr]))
    base = b + sum(w[i] * ST[i] for i in range(3)); g = max(G, key=lambda v: A(y[tr], (base + v * x)[tr])); gs.append((w, float(g)))
    for k, m in BK.items(): mt = te & m; res[k].append(A(y[mt], (base + g * x)[mt]) - A(y[mt], base[mt]))
print('stack weights / g per half', gs)
for k in BK: d = np.array(res[k]) * 1e6; print(f'  {k:12s} J6 gain on stack {d.mean():+7.1f} [{" ".join(f"{v:+.0f}" for v in d)}]e-6')
