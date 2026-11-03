# R8 ITEM SIDE (magpie, 3 Nov): item vectors refit / reweighted with users fixed at form (a) (mean direction).
# Everything from data < C4 (events < C4 and logged history clicks < C4). Outputs work_c5/r8_<arm>.npy (rows may carry a
# norm = per-item sharpness; evaluate with mg_r6_forms.py KEEPNORM=1) or a candidate-side file for the bilinear arm.
#   ARM=post  (1) closed-form vMF posterior mean: unit(k0 * V0 + sum_clickers u - a * w * sum_skippers u), grid
#   ARM=em    (2)+(4) EM: users = LOO mean direction of the current V (fixed in a round); items refit on all events
#             < C4 by the 11-way MNL with outside option, anchored to V0 with strength LAM; optional per-item log-sharpness
#             s_i with ridge RHO (SHARP=1); ROUNDS rounds, EPOCHS epochs each.
#   ARM=bil   (5) 16-D FT items, users 16-D mean direction, utility q' M v with M = A B^T (rank 8) learned on events < C4.
import os, sys, time, numpy as np, torch
sys.path.insert(0, 'tools/loop')
from mg_c4_twin3_common import C4, NU, NI, unit, rep_flags
t0 = time.time()
def log(*a): print(f'[{time.time() - t0:4.0f}s]', *a, flush=True)
ARM = os.environ.get('ARM', 'post'); torch.manual_seed(0); torch.set_num_threads(8)
T = np.load('data/train.npz'); o = np.argsort(T['r_ev'], kind='stable')
C = T['r_item'][o].reshape(-1, 10).astype(np.int64); Y = T['r_click'][o].reshape(-1, 10).astype(bool)
eu = T['e_user'].astype(np.int64); ets = T['e_ts'].astype(np.int64); hoff = T['h_off']; hitem = T['h_item'].astype(np.int64); hts = T['h_ts'].astype(np.int64)
REP, _ = rep_flags(C, hoff, hitem)
pre = np.flatnonzero(ets < C4); hu = np.repeat(eu, np.diff(hoff)); ok = hts < C4
key = np.unique(np.r_[hu[ok] * NI + hitem[ok], np.repeat(eu[pre], 10)[Y[pre].ravel()] * NI + C[pre][Y[pre]]])
cu, ci = key // NI, key % NI
nev = np.bincount(eu[pre], minlength=NU).astype(float); nhc = np.bincount(eu[pre], weights=Y[pre].any(1), minlength=NU)
r0 = nhc.sum() / nev.sum(); chat = np.log(((nhc + 5 * r0) / (nev + 5)) / (1 - (nhc + 5 * r0) / (nev + 5)))
V0 = unit(np.load(f'data/sphfit_c{C4}_k24_lw.npy').astype(np.float64))
ni = np.bincount(ci, minlength=NI).astype(float)

def usum(V): S = np.zeros((NU, V.shape[1])); np.add.at(S, cu, V[ci]); return S

if ARM == 'post':
    sk = ~Y[pre]; s = np.unique(np.repeat(eu[pre], 10)[sk.ravel()] * NI + C[pre][sk]); s = s[~np.isin(s, key)]
    su, si = s // NI, s % NI
    U = unit(usum(V0))
    Sc = np.zeros((NI, 8)); np.add.at(Sc, ci, U[cu]); Ss = np.zeros((NI, 8)); np.add.at(Ss, si, U[su])
    for k0 in (5.0, 20.0, 80.0):
        for a in (0.0, 0.05, 0.15):
            Vp = unit(k0 * V0 + Sc - a * Ss); np.save(f'work_c5/r8_post_k{k0:g}_a{a:g}.npy', Vp.astype(np.float32))
            log(f'post k0 {k0} a {a}: mean cos to V0 {(Vp * V0).sum(1).mean():.4f}')
    sys.exit(0)

E = pre; nE = len(E)
Ce, Ye, Re = torch.tensor(C[E]), torch.tensor(Y[E]), torch.tensor(REP[E].astype(np.float32))
yo = torch.tensor((~Y[E].any(1)).astype(np.float32)); Ue = torch.tensor(eu[E]); ch = torch.tensor(chat[eu[E]].astype(np.float32))
own = np.where(Y[E].any(1), C[E][np.arange(nE), Y[E].argmax(1)], -1); own_t = torch.tensor(own)
rng = np.random.default_rng(0); perm = rng.permutation(nE); dv = perm[: nE // 10]; trn = perm[nE // 10:]

if ARM == 'em':
    LAM = float(os.environ.get('LAM', 1.0)); RHO = float(os.environ.get('RHO', 1.0)); SHARP = int(os.environ.get('SHARP', 0))
    ROUNDS = int(os.environ.get('ROUNDS', 2)); EPOCHS = int(os.environ.get('EPOCHS', 3)); LR = float(os.environ.get('LR', 3e-3))
    V = torch.nn.Parameter(torch.tensor(V0, dtype=torch.float32)); V0t = torch.tensor(V0, dtype=torch.float32)
    s_i = torch.nn.Parameter(torch.zeros(NI)); sc = torch.nn.Parameter(torch.tensor([3.3, 0.36, 0.5, 1.0]))   # beta, gamma, c0, c1
    opt = torch.optim.Adam([{'params': [V], 'lr': LR}, {'params': [s_i], 'lr': 0.01}, {'params': [sc], 'lr': 0.01}])
    nn_ = torch.tensor(ni.astype(np.float32))
    def loss_fn(idx, Us):
        idx = torch.tensor(idx); c = Ce[idx]; u = Ue[idx]; ow = own_t[idx]
        q = Us[u] - torch.where((ow >= 0)[:, None], V.detach()[ow.clamp(min=0)], torch.zeros(1, 8))   # LOO (users fixed)
        q = q / q.norm(dim=1, keepdim=True).clamp(min=1e-9)
        vc = V[c]; f = torch.einsum('nd,nkd->nk', q, vc)
        if SHARP: f = f * torch.exp(s_i[c])
        z = sc[0] * f + sc[1] * Re[idx]; z0 = sc[2] + sc[3] * ch[idx]
        zz = torch.cat([z, z0[:, None]], 1); yy = torch.cat([Ye[idx].float(), yo[idx][:, None]], 1)
        return -(torch.log_softmax(zz, 1) * yy).sum(1).mean()
    B = 20000
    for r in range(ROUNDS):
        Us = torch.tensor(usum(V.detach().numpy().astype(np.float64)), dtype=torch.float32)        # users re-centred
        for ep in range(EPOCHS):
            o_ = rng.permutation(trn)
            for j in range(0, len(o_), B):
                opt.zero_grad(); L = loss_fn(o_[j:j + B], Us)
                L = L + LAM / nE * ((V - V0t) ** 2).sum() * (len(o_[j:j + B]) / 1.0) / len(o_[j:j + B]) * 1.0
                if SHARP: L = L + RHO / nE * (s_i ** 2).sum()
                L.backward(); opt.step()
                with torch.no_grad(): V.div_(V.norm(dim=1, keepdim=True).clamp(min=1e-9))
            with torch.no_grad(): dl = float(sum(loss_fn(dv[k:k + 50000], Us) * len(dv[k:k + 50000]) for k in range(0, len(dv), 50000)) / len(dv))
            log(f'round {r + 1} epoch {ep + 1}: dev NLL {dl:.5f}  sc {np.round(sc.detach().numpy(), 3)}  cos(V, V0) {float((V * V0t).sum(1).mean()):.4f}'
                + (f'  s_i sd {float(s_i.std()):.3f}' if SHARP else ''))
    out = V.detach().numpy() * (np.exp(s_i.detach().numpy())[:, None] if SHARP else 1.0)
    tag = f'em_l{LAM:g}_r{ROUNDS}' + (f'_s{RHO:g}' if SHARP else ''); np.save(f'work_c5/r8_{tag}.npy', out.astype(np.float32)); log(f'saved r8_{tag}')

if ARM == 'bil':
    Vf = np.load(f'data/ft_c{C4}_k16_r0.4_c0.35_e16_lw0.3.npz')['V'].astype(np.float64); Vf = unit(Vf); Dv = Vf.shape[1]
    Vt = torch.tensor(Vf, dtype=torch.float32); Us = torch.tensor(usum(Vf), dtype=torch.float32)
    A = torch.nn.Parameter(torch.eye(Dv)[:, :8] + 0.01 * torch.randn(Dv, 8)); Bm = torch.nn.Parameter(torch.eye(Dv)[:, :8] + 0.01 * torch.randn(Dv, 8))
    sc = torch.nn.Parameter(torch.tensor([3.3, 0.36, 0.5, 1.0])); opt = torch.optim.Adam([A, Bm, sc], lr=0.01)
    def loss_fn(idx):
        idx = torch.tensor(idx); c = Ce[idx]; u = Ue[idx]; ow = own_t[idx]
        q = Us[u] - torch.where((ow >= 0)[:, None], Vt[ow.clamp(min=0)], torch.zeros(1, Dv)); q = q / q.norm(dim=1, keepdim=True).clamp(min=1e-9)
        f = torch.einsum('nd,nkd->nk', q @ A, Vt[c] @ Bm)
        z = sc[0] * f + sc[1] * Re[idx]; z0 = sc[2] + sc[3] * ch[idx]
        zz = torch.cat([z, z0[:, None]], 1); yy = torch.cat([Ye[idx].float(), yo[idx][:, None]], 1)
        return -(torch.log_softmax(zz, 1) * yy).sum(1).mean()
    for ep in range(4):
        o_ = rng.permutation(trn)
        for j in range(0, len(o_), 20000):
            opt.zero_grad(); loss_fn(o_[j:j + 20000]).backward(); opt.step()
        with torch.no_grad(): log(f'bil epoch {ep + 1}: dev NLL {float(loss_fn(dv)):.5f}')
    with torch.no_grad():
        np.save('work_c5/r8_bil_user.npy', (Vt @ A).numpy()); np.save('work_c5/r8_bil_cand.npy', (Vt @ Bm).numpy())
    log('saved r8_bil_user / r8_bil_cand (history side / candidate side)')
