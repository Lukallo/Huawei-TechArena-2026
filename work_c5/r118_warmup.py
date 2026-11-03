# R118 (magpie): is the WARM-UP generator different from the train generator? Same code on REAL and TWIN (train.npz format).
# (1) users with >= 10 warm-up clicks (history h_ts < T0) AND >= 10 in-window slate clicks (events < C4): u_warm = unit(sum V over
#     warm-up clicks) (the warm-up likelihood is linear in u: its MAP direction IS this sum), u_train = MNL MAP on the user's train
#     events at beta 14 with V fixed at the dataset's joint-MAP b14 (outside c 3.5, projected gradient on S^7, init = Rocchio of
#     train clicks); report median cos(u_warm, u_train). (2) beta_warm: NOT identifiable on real data (warm-up clicks have no slates);
#     skipped. (3) repeat CTR for candidates whose earlier history click was a warm-up click (h_ts < T0) vs an in-window click.
import sys, numpy as np, torch
DATA, JOINT = sys.argv[1], sys.argv[2]; T0, DAY = 1737331200, 86400; C4, NU, NI = T0 + 4 * DAY, 54456, 50000; B, C = 14.0, 3.5
T = np.load(f'{DATA}/train.npz'); o = np.argsort(T['r_ev'], kind='stable'); cand = T['r_item'][o].reshape(-1, 10).astype(np.int64); yev = T['r_click'][o].reshape(-1, 10).astype(bool)
e_ts, eu = T['e_ts'], T['e_user'].astype(np.int64); hoff, hitem, hts = T['h_off'], T['h_item'].astype(np.int64), T['h_ts']
z_ = np.load(JOINT); V = torch.from_numpy(z_['V']); V = V / V.norm(dim=1, keepdim=True).clamp(min=1e-9); Vn = V.numpy()
hu = np.repeat(eu, np.diff(hoff)); mw = hts < T0
wk = np.unique(hu[mw] * NI + hitem[mw]); wu, wi = wk // NI, wk % NI; nw = np.bincount(wu, minlength=NU)
Sw = np.zeros((NU, 8)); np.add.at(Sw, wu, Vn[wi])
pe = np.flatnonzero(e_ts < C4); ntr = np.bincount(eu[pe], weights=yev[pe].any(1), minlength=NU)
users = np.flatnonzero((nw >= 10) & (ntr >= 10))
sel = pe[np.isin(eu[pe], users)]; uidx = np.full(NU, -1); uidx[users] = np.arange(len(users))
ue = torch.from_numpy(uidx[eu[sel]]); Ce = torch.from_numpy(cand[sel]); Ye = torch.from_numpy(yev[sel].astype(np.float32)); yo = (Ye.sum(1) == 0).float()
St = np.zeros((len(users), 8)); np.add.at(St, uidx[eu[sel]], (Vn[cand[sel]] * yev[sel][:, :, None]).sum(1))
u = torch.from_numpy(St / (np.linalg.norm(St, axis=1, keepdims=True) + 1e-9)).float()
for it in range(60):   # projected gradient ascent on the sphere (train-only MNL likelihood)
    u.requires_grad_(True); z = B * torch.einsum('ed,ekd->ek', u[ue], V[Ce]); zz = torch.cat([z, torch.full((len(z), 1), C)], 1)
    ll = (torch.log_softmax(zz, 1) * torch.cat([Ye, yo[:, None]], 1)).sum(); g, = torch.autograd.grad(ll, u)
    with torch.no_grad(): u = u + 0.05 * g / torch.bincount(ue, minlength=len(users)).float().clamp(min=1)[:, None]; u = u / u.norm(dim=1, keepdim=True)
uw = Sw[users] / (np.linalg.norm(Sw[users], axis=1, keepdims=True) + 1e-9)
cos = (uw * u.detach().numpy()).sum(1); cos_r = (uw * St / (np.linalg.norm(St, axis=1, keepdims=True) + 1e-9)).sum(1)
print(f'{DATA}: users with >=10 warm-up and >=10 train clicks: {len(users):,}; median cos(u_warm, u_train MAP) {np.median(cos):.3f} '
      f'(Rocchio train {np.median(cos_r):.3f})')
# (3) repeat CTR by the source of the earlier click (within the event's own visible history)
rep_w, rep_t = [], []
for e in pe[:: max(1, len(pe) // 120000)]:
    hi = hitem[hoff[e]:hoff[e + 1]]; ht = hts[hoff[e]:hoff[e + 1]]
    if not len(hi): continue
    for j in range(10):
        m = hi == cand[e, j]
        if m.any():
            (rep_w if ht[m].max() < T0 else rep_t).append(yev[e, j])
lo = lambda p: np.log(p / (1 - p))
pw, pt = np.mean(rep_w), np.mean(rep_t)
print(f'   repeat CTR, earlier click warm-up {pw:.4f} (n {len(rep_w):,}) vs in-window {pt:.4f} (n {len(rep_t):,}); log-odds gap {lo(pw) - lo(pt):+.3f}')
