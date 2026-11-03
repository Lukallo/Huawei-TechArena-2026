# R110 follow-ups (Marsellus 23:22): (1) dual-role b_i: corr(fitted item intercept, log impressions < C4), real vs twin;
# (2) c_u_MAP per user (outside constant, U, V fixed at the joint b14 MAP, diagonal Newton, L2 0.5 toward 3.5) by warm-up click count.
import sys, numpy as np, torch
DATA, JOINT = sys.argv[1], sys.argv[2]; T0, DAY = 1737331200, 86400; C4, NI, NU = T0 + 4 * DAY, 50000, 54456; B, C = 14.0, 3.5
T = np.load(f'{DATA}/train.npz'); o = np.argsort(T['r_ev'], kind='stable'); cand = T['r_item'][o].reshape(-1, 10); yev = T['r_click'][o].reshape(-1, 10)
pe = np.flatnonzero(T['e_ts'] < C4); eu = torch.from_numpy(T['e_user'][pe].astype(np.int64)); Ce = torch.from_numpy(cand[pe].astype(np.int64)); Ye = torch.from_numpy(yev[pe].astype(np.float32))
z_ = np.load(JOINT); U = torch.from_numpy(z_['U']); V = torch.from_numpy(z_['V']); U = U / U.norm(dim=1, keepdim=True).clamp(min=1e-9); V = V / V.norm(dim=1, keepdim=True).clamp(min=1e-9)
S = B * torch.einsum('ed,ekd->ek', U[eu], V[Ce]); yo = (Ye.sum(1) == 0).float(); Cf = Ce.reshape(-1)
nshow = torch.bincount(Cf, minlength=NI).float()
b = torch.zeros(NI)
for it in range(12):
    z = S + b[Ce]; p = torch.softmax(torch.cat([z, torch.full((len(z), 1), C)], 1), 1)[:, :10]
    g = torch.zeros(NI).index_add_(0, Cf, (Ye - p).reshape(-1)) - b; h = torch.zeros(NI).index_add_(0, Cf, (p * (1 - p)).reshape(-1)) + 1
    b = b + 0.8 * g / h; b = b - b[nshow > 0].mean() * (nshow > 0).float()
bb, n = b.numpy(), nshow.numpy(); m = n >= 50
print(f'{DATA}: (1) corr(b_i, log impressions) items >= 50 showings: {np.corrcoef(bb[m], np.log(n[m]))[0, 1]:+.3f}; all shown: {np.corrcoef(bb[n > 0], np.log(n[n > 0]))[0, 1]:+.3f}')
# (2) per-user outside constant
cu = torch.full((NU,), C); nev = torch.bincount(eu, minlength=NU).float()
for it in range(12):
    p0 = torch.softmax(torch.cat([S, cu[eu][:, None]], 1), 1)[:, 10]
    g = torch.zeros(NU).index_add_(0, eu, yo - p0) - 0.5 * (cu - C); h = torch.zeros(NU).index_add_(0, eu, p0 * (1 - p0)) + 0.5
    cu = cu + 0.8 * g / h
hu = np.repeat(T['e_user'].astype(np.int64), np.diff(T['h_off'])); mw = T['h_ts'] < T0
wk = np.unique(hu[mw] * NI + T['h_item'][mw]); nw = np.bincount(wk // NI, minlength=NU)
c_np, ne = cu.numpy(), nev.numpy(); has = ne >= 3
for lo, hi in ((0, 0), (1, 4), (5, 14), (15, 10**9)):
    mm = has & (nw >= lo) & (nw <= hi)
    print(f'   (2) warm-up clicks {lo}-{hi}: users {mm.sum():6d}  c_u_MAP mean {c_np[mm].mean():.3f}  sd {c_np[mm].std():.3f}')
