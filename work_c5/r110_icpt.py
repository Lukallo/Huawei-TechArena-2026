# R110 (a): free per-item intercepts b_i with U, V fixed at the joint-MAP b14 fit (outside c 3.5), MNL on events < C4, light L2,
# sum b_i = 0. sd(b_i) on REAL vs the TWIN (no intercepts in its generator), overall and by item showing count.
import sys, numpy as np, torch
DATA, JOINT = sys.argv[1], sys.argv[2]; C4, NI = 1737331200 + 4 * 86400, 50000; B, C, L2 = 14.0, 3.5, 1.0
T = np.load(f'{DATA}/train.npz'); o = np.argsort(T['r_ev'], kind='stable'); cand = T['r_item'][o].reshape(-1, 10); yev = T['r_click'][o].reshape(-1, 10)
pe = np.flatnonzero(T['e_ts'] < C4); eu = torch.from_numpy(T['e_user'][pe].astype(np.int64)); Ce = torch.from_numpy(cand[pe].astype(np.int64)); Ye = torch.from_numpy(yev[pe].astype(np.float32))
z_ = np.load(JOINT); U = torch.from_numpy(z_['U']); V = torch.from_numpy(z_['V'])
U = U / U.norm(dim=1, keepdim=True).clamp(min=1e-9); V = V / V.norm(dim=1, keepdim=True).clamp(min=1e-9)
S = B * torch.einsum('ed,ekd->ek', U[eu], V[Ce]); yo = (Ye.sum(1) == 0).float()
b = torch.zeros(NI); nshow = torch.bincount(Ce.reshape(-1), minlength=NI).float(); Cf = Ce.reshape(-1)
for it in range(12):   # damped diagonal Newton on the per-item intercepts, recentred (sum 0) each step
    z = S + b[Ce]; zz = torch.cat([z, torch.full((len(z), 1), C)], 1); p = torch.softmax(zz, 1)[:, :10]
    g = torch.zeros(NI).index_add_(0, Cf, (Ye - p).reshape(-1)) - L2 * b
    h = torch.zeros(NI).index_add_(0, Cf, (p * (1 - p)).reshape(-1)) + L2
    b = b + 0.8 * g / h; b = b - b[nshow > 0].mean() * (nshow > 0).float()
    if it in (0, 5, 11): print(f'  iter {it}: mean |grad| {float(g.abs().mean()):.3f}, sd(b) {float(b[nshow > 0].std()):.4f}', flush=True)
bb = b.detach().numpy(); n = nshow.numpy(); hh = h.numpy()
print(f'{DATA}: sd(b_i) all shown items {bb[n > 0].std():.4f}')
for lo, hi in ((1, 9), (10, 49), (50, 199), (200, 10**9)):
    m = (n >= lo) & (n <= hi)
    if m.sum() == 0: continue
    nv = (1.0 / hh[m]).mean(); ex = bb[m].var() - nv
    print(f'   items shown {lo}-{hi}: {m.sum():6d}  sd(b) {bb[m].std():.4f}  noise var {nv:.4f}  EXCESS var {ex:+.4f} (sd {np.sqrt(max(ex, 0)):.3f})')
