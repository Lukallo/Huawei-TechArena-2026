import sys, numpy as np
from scipy.special import ndtri
from sklearn.metrics import roc_auc_score as A
O = '/home/user/work/jout'; L = lambda n: np.load(n).astype(np.float64).ravel(); z = lambda v: (v - v.mean()) / v.std()
def avgcol(tag, side, seeds):
    S = np.mean([np.load(f'{O}/jclraw_{tag}{"" if s == 0 else f"_s{s}"}_{side}.npy').astype(np.float64) for s in seeds], 0).reshape(-1, 10)
    l = np.log(S + 1e-12); d = (l - l.mean(1, keepdims=True)).ravel(); return z(d)
tag = sys.argv[1]; va = avgcol(tag, 'va', list(range(int(__import__('os').environ.get('NS', 4))))); d6 = avgcol(tag, 'd6', list(range(int(__import__('os').environ.get('NS', 4)))))
np.save(f'{O}/jcl_{tag}_n{__import__('os').environ.get('NS', 4)}_va.npy', va.astype(np.float32)); np.save(f'{O}/jcl_{tag}_n{__import__('os').environ.get('NS', 4)}_d6.npy', d6.astype(np.float32))
sys.argv = ['x']; sys.path.insert(0, '/home/user/work/jules'); import jgate as J
J.GR = np.round(np.arange(-0.05, 0.0801, 0.0025), 4); d, gs, st = J.gate(va, J.P5, J.P5); bs = J.boot(st, J.P5, 1000)
print(f'VAL ADD on P5: {d.mean():+.7f} [{" ".join(f"{v*1e6:.1f}" for v in d)}]e-6 g {[float(v) for v in gs]} sel {d[:2].mean():+.7f} conf {d[2:].mean():+.7f} P {(bs > 0).mean():.3f}', flush=True)
T = np.load('/home/user/cdev/data/train.npz'); r6 = np.load('magpie_d6_rows.npy'); y = T['r_click'][r6].astype(np.int8); n = len(y); E = n // 10
b0 = ndtri(np.clip(L('box5_d6_base_va.npy'), 1e-7, 1 - 1e-7)); F = [z(L('magpie_d6_f24.npy')), z(L('magpie_d6_r102.npy')), z(L('wolf_w6b_d6.npy'))]
GA = np.round(np.arange(0, 0.401, 0.02), 3); GX = J.GR
rng = np.random.default_rng(0); S = []
for _ in range(2):
    h = np.repeat(rng.random(E) < 0.5, 10); S += [h, ~h]
dd = []; gg = []; stA = np.zeros(n); stB = np.zeros(n)
for k, tr in enumerate(S):
    te = ~tr; g3 = [0.0] * 3
    for _ in range(2):
        for j in range(3): g3[j] = max(GA, key=lambda v: A(y[tr], (b0 + sum((v if i == j else g3[i]) * F[i] for i in range(3)))[tr]))
    a = b0 + sum(g3[i] * F[i] for i in range(3)); gx = max(GX, key=lambda v: A(y[tr], (a + v * d6)[tr]))
    dd.append(A(y[te], (a + gx * d6)[te]) - A(y[te], a[te])); gg.append(float(gx))
    if k >= 2: stA[te] = a[te]; stB[te] = (a + gx * d6)[te]
dd = np.array(dd); rb = np.random.default_rng(1)
def wauc(s, w):
    _, inv = np.unique(s, return_inverse=True); wp = np.bincount(inv, w * y); wn = np.bincount(inv, w * (1 - y)); cn = np.cumsum(wn) - wn; return ((cn + .5 * wn) * wp).sum() / (wp.sum() * wn.sum())
bs = np.array([wauc(stB, w) - wauc(stA, w) for w in (np.repeat(np.bincount(rb.integers(0, E, E), minlength=E).astype(float), 10) for _ in range(1000))])
print(f'D6 ADD on d6_base + A: {dd.mean():+.7f} [{" ".join(f"{v*1e6:.1f}" for v in dd)}]e-6 g {gg} conf {dd[2:].mean():+.7f} P {(bs > 0).mean():.3f}')
