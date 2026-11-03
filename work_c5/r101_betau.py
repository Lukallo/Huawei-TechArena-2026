# R101 (3) pre-check: per-user choice sharpness eta_u (beta_u = 14 * eta_u) at the joint b14 MAP, events < C4, ridge toward 1.
# Newton on each user's 1-D log-likelihood (11-way with outside c 3.5); report sd(eta_u) by user activity. Skip arm if sd < 0.3.
import numpy as np, torch
T0, DAY = 1737331200, 86400; C4 = T0 + 4 * DAY; NU, NI = 54456, 50000; B, C, LAM = 14.0, 3.5, float(__import__('os').environ.get('LAM', 2.0))
T = np.load('data/train.npz'); o = np.argsort(T['r_ev'], kind='stable'); cand = T['r_item'][o].reshape(-1, 10); yev = T['r_click'][o].reshape(-1, 10)
pe = np.flatnonzero(T['e_ts'] < C4); eu = torch.from_numpy(T['e_user'][pe].astype(np.int64)); Ce = torch.from_numpy(cand[pe].astype(np.int64)); Ye = torch.from_numpy(yev[pe].astype(np.float32))
z_ = np.load('work_c5/r101/joint_b14.npz'); U = torch.from_numpy(z_['U']); V = torch.from_numpy(z_['V']); V = V / V.norm(dim=1, keepdim=True).clamp(min=1e-9)
Un = U / U.norm(dim=1, keepdim=True).clamp(min=1e-9)
s = B * torch.einsum('ed,ekd->ek', Un[eu], V[Ce])            # base utilities at eta = 1
eta = torch.ones(NU)
for it in range(8):
    z = eta[eu][:, None] * s; zz = torch.cat([z, torch.full((len(z), 1), C)], 1); p = torch.softmax(zz, 1)[:, :10]
    g1 = (Ye * s).sum(1) - (p * s).sum(1)                      # d ll / d eta per event
    h1 = (p * s * s).sum(1) - (p * s).sum(1) ** 2              # -d2 ll / d eta2 per event
    G = torch.zeros(NU).index_add_(0, eu, g1) - LAM * (eta - 1); H = torch.zeros(NU).index_add_(0, eu, h1) + LAM
    eta = (eta + G / H).clamp(0.05, 5)
n = np.bincount(eu.numpy(), minlength=NU); e = eta.numpy()
for lo, hi in ((1, 4), (5, 19), (20, 59), (60, 10**9)):
    m = (n >= lo) & (n <= hi); print(f'users with {lo}-{hi} events: {m.sum():6d}  eta mean {e[m].mean():.3f} sd {e[m].std():.3f}')
m = n > 0; print(f'ALL users with events: sd(eta) {e[m].std():.3f} (skip arm (3) if < 0.3); ridge lambda {LAM}')
