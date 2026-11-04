#!/usr/bin/env python3
"""R178 bootstrap joint-b14 V (wolf). Same algorithm as tools/loop/mg_r101_f24pp.py's joint MAP (fm_b2_joint: users / items on the unit
ball of R^8, exact 11-way MNL with outside c 3.5, warm-up clicks as B u.v, alternating FISTA blocks, OUTER passes), but each USER carries a
bootstrap multiplicity c_u ~ Multinomial-resample (BSEED; BSEED = -1 -> all ones = the full-data fit): its events' and warm-ups' gradient
terms are multiplied by c_u (users with c_u = 0 drop out of the item update; their own u is still fitted with weight 1 so U stays defined).
  CUTDAY=4|6|7 BSEED=k VSTART=<npy> OUT=<npz> python wolf_bootV.py
"""
import os, time, numpy as np, torch
t0 = time.time(); say = lambda *a: print(f'[{time.time() - t0:5.0f}s]', *a, flush=True)
torch.set_num_threads(int(os.environ.get('NT', 4)))
T0, DAY, NU, NI, B, C = 1737331200, 86400, 54456, 50000, 14.0, 3.5
CUT = T0 + int(os.environ.get('CUTDAY', 4)) * DAY; BSEED = int(os.environ.get('BSEED', -1)); OUTER = int(os.environ.get('OUTER', 4))
T = np.load(os.environ.get('TRAIN', '/home/user/cdev/data/train.npz')); T = {k: T[k] for k in T.files}
o = np.argsort(T['r_ev'], kind='stable'); cand = T['r_item'][o].reshape(-1, 10); yev = T['r_click'][o].reshape(-1, 10)
pe = np.flatnonzero(T['e_ts'] < CUT); eu = torch.from_numpy(T['e_user'][pe].astype(np.int64)); Ce = torch.from_numpy(cand[pe].astype(np.int64))
Ye = torch.from_numpy(yev[pe].astype(np.float32)); Cf = Ce.reshape(-1)
hu = np.repeat(T['e_user'].astype(np.int64), np.diff(T['h_off'])); m = T['h_ts'] < T0
k = np.unique((hu[m] * NI + T['h_item'][m]) * (1 << 22) + (T['h_ts'][m] - T0 + 30 * DAY) // 60)
wu = torch.from_numpy(k // (NI * (1 << 22))); wi = torch.from_numpy((k // (1 << 22)) % NI)
if BSEED >= 0:
    act = np.unique(np.r_[T['e_user'][pe], wu.numpy()]); r = np.random.default_rng(BSEED)
    cu = np.bincount(r.choice(act, len(act)), minlength=NU).astype(np.float32)
else:
    cu = np.ones(NU, np.float32)
cu_t = torch.from_numpy(cu); ce = cu_t[eu]; cw = cu_t[wu]
nev = torch.bincount(eu, minlength=NU).float(); nimp = torch.zeros(NI).index_add_(0, Cf, ce.repeat_interleave(10))
Lu = B ** 2 * (0.5 * nev + 1e-3); Li = B ** 2 * (0.25 * nimp + 1e-3)
V = torch.from_numpy(np.load(os.environ['VSTART']).astype(np.float32)) if os.environ['VSTART'].endswith('.npy') else torch.from_numpy(np.load(os.environ['VSTART'])['V']).float()
say(f'cut {CUT} bseed {BSEED}: events {len(pe):,}, warm {len(k):,}, users in sample {int((cu > 0).sum()):,}')
def probs(U, V):
    z = B * torch.einsum('ed,ekd->ek', U[eu], V[Ce]); lse = torch.logsumexp(torch.cat([z, torch.full((len(z), 1), C)], 1), 1); return torch.exp(z - lse[:, None])
def step(U, V, which, iters=150):
    X = (U if which == 'u' else V).clone(); Xp = X.clone(); tk = 1.0
    for _ in range(iters):
        tn = (1 + (1 + 4 * tk * tk) ** 0.5) / 2; Yb = X + ((tk - 1) / tn) * (X - Xp); tk = tn
        Uc, Vc = (Yb, V) if which == 'u' else (U, Yb); r = Ye - probs(Uc, Vc)
        if which == 'u':
            g = B * torch.zeros(NU, 8).index_add_(0, eu, (r[:, :, None] * Vc[Ce]).sum(1)) + B * torch.zeros(NU, 8).index_add_(0, wu, Vc[wi]); Xn = Yb + g / Lu[:, None]
        else:
            g = B * torch.zeros(NI, 8).index_add_(0, Cf, (ce[:, None, None] * r[:, :, None] * Uc[eu][:, None, :]).reshape(-1, 8)) + B * torch.zeros(NI, 8).index_add_(0, wi, cw[:, None] * Uc[wu]); Xn = Yb + g / Li[:, None]
        Xn = Xn / torch.clamp(Xn.norm(dim=1, keepdim=True), min=1.0); Xp, X = X, Xn
    return X
S0 = torch.zeros(NU, 8).index_add_(0, wu, V[wi]) + torch.zeros(NU, 8).index_add_(0, eu, (Ye[:, :, None] * V[Ce]).sum(1)); U = S0 / (S0.norm(dim=1, keepdim=True) + 1e-9)
for it in range(OUTER):
    U = step(U, V, 'u'); V = step(U, V, 'v'); say(f'outer {it}')
np.savez(os.environ['OUT'], U=U.numpy(), V=V.numpy(), cu=cu); say('saved', os.environ['OUT'])
