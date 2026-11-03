# R23 TWIN BAYES CEILING AT OUR DATA VOLUME (magpie, 3 Nov).
# Posterior over user and item taste directions on twin v3 with the TRUE generator parameters fixed (beta, a, b, gamma,
# c_u, exposure basis/mix), from the data a team actually has before C4: logged slates of events < C4 (clicked and
# no-click, 11-way with outside option) + warm-up clicks as forced choices whose 9 companions come from ANOTHER warm-up
# pseudo-slate of the same user (the real data has no warm-up slates; same sampler distribution, not the actual slate).
# Parametrisation u = x_u / |x_u|, v = x_v / |x_v|, prior x ~ N(0, I) (uniform directions). Sampler: preconditioned
# unadjusted Langevin, full batch, per-row step eps0 / (1 + n_row). Init: sphfit vectors (twin) and their Rocchio users.
# Saves thinned samples to work_c5/r23_samples.npz; scores posterior-mean direction cos-to-truth by bucket.
import os, sys, json, time, numpy as np, torch
sys.path.insert(0, 'tools/loop')
from mg_c4_twin3_common import C4, NU, NI, unit, user_sum
t0 = time.time()
def log(*a): print(f'[{time.time() - t0:5.0f}s]', *a, flush=True)
torch.set_num_threads(int(os.environ.get('NT', 8))); torch.manual_seed(0); rng = np.random.default_rng(0)
BURN = int(os.environ.get('BURN', 300)); STEPS = int(os.environ.get('STEPS', 1000)); THIN = int(os.environ.get('THIN', 20))
EPS0 = float(os.environ.get('EPS0', 0.02))
D_ = 'work_c4/twin3'; T = np.load(f'{D_}/train.npz'); Z = np.load(f'{D_}/twin.npz'); TR = np.load(f'{D_}/truth.npz')
P = json.loads(str(TR['params']))
eu = T['e_user'].astype(np.int64); ets = T['e_ts']
C = T['r_item'].reshape(-1, 10).astype(np.int64); Y = T['r_click'].reshape(-1, 10).astype(bool)
pre = np.flatnonzero(ets < C4); Cp, Yp, Up = C[pre], Y[pre], eu[pre]; Rp = Z['rep'][pre].astype(np.float32)
lab = np.maximum(TR['lab'], 0); E, G, mg, LPI = TR['E'], TR['G'], TR['mg'], TR['LPI']
def expo(u, it):   # true exposure utility (fixed)
    return P['a'] * LPI[u, lab[it]] + P['b'] * np.einsum('...d,...d->...', E[u], G[it] - mg[lab[it]])
Xp = expo(Up[:, None], Cp).astype(np.float32)
cu = (P['c0'] + P['sigma'] * TR['ZU']).astype(np.float32)
# warm-up: clicked item + companions from another warm slate of the same user (shift by one within user)
Wu, Wts, wclk, Cw = Z['Wu'].astype(np.int64), Z['Wts'], Z['wclk'].astype(np.int64), Z['Cw'].astype(np.int64)
wo = np.lexsort((Wts, Wu)); Wu, wclk, Cw = Wu[wo], wclk[wo], Cw[wo]
first = np.r_[0, np.flatnonzero(Wu[1:] != Wu[:-1]) + 1]; cntw = np.diff(np.r_[first, len(Wu)])
start = np.repeat(first, cntw); pos = np.arange(len(Wu)) - start; other = start + (pos + 1) % np.maximum(np.repeat(cntw, cntw), 1)
comp = Cw[other]; comp = np.where(comp == wclk[:, None], Cw[(other + 1 - start) % np.maximum(np.repeat(cntw, cntw), 1) + start], comp)
Cwm = np.c_[wclk, comp[:, :9]]; Xw = expo(Wu[:, None], Cwm).astype(np.float32)
log(f'events < C4 {len(pre):,} (has-click {Yp.any(1).mean():.4f}); warm-up choices {len(Wu):,}; params {P}')
# init
V0 = unit(np.load(f'{D_}/sphfit_c{C4}_k14_lw.npy').astype(np.float64)) if os.path.exists(f'{D_}/sphfit_c{C4}_k14_lw.npy') else unit(np.load('work_c5/V_sphfit.npy').astype(np.float64))
key = np.unique(np.r_[np.repeat(Up, 10)[Yp.ravel()] * NI + Cp[Yp], Wu * NI + wclk]); U0 = unit(user_sum(key // NI, key % NI, V0))
U0[np.linalg.norm(U0, axis=1) < 0.5] = unit(rng.standard_normal(((np.linalg.norm(U0, axis=1) < 0.5).sum(), 8)))
PMODE = os.environ.get('PARAMS', 'true')
if PMODE == 'est':   # clean test: no truth parameters. beta, gamma, outside c0 + c1 * logit(user no-click rate) fitted by ML on events
    # < C4 with the truth-free init (sphfit V, Rocchio U); exposure utility dropped (sphfit has none); warm-up companions as before.
    from scipy.optimize import minimize
    _n = np.bincount(Up, minlength=NU).astype(float); _k = np.bincount(Up, weights=~Yp.any(1), minlength=NU)
    _r0 = _k.sum() / _n.sum(); _rt = (_k + 5 * _r0) / (_n + 5); chat = np.log(_rt / (1 - _rt))
    F0 = np.einsum('nd,nkd->nk', U0[Up], V0[Cp]); yo = (~Yp.any(1)).astype(float)
    def nll_(th):
        z = th[0] * F0 + th[1] * Rp; z0 = th[2] + th[3] * chat[Up]; m = np.maximum(z.max(1), z0)
        return -((z * Yp).sum(1) + z0 * yo - (m + np.log(np.exp(z - m[:, None]).sum(1) + np.exp(z0 - m)))).mean()
    th = minimize(nll_, np.array([5.0, 0.3, 1.0, 1.0]), method='L-BFGS-B').x
    P = dict(P, beta=float(th[0]), gamma=float(th[1]))
    Xp = np.zeros_like(Xp); Xw = np.zeros_like(Xw); cu = (th[2] + th[3] * chat).astype(np.float32)
    log(f'PARAMS=est: beta {th[0]:.3f} gamma {th[1]:.3f} c0 {th[2]:.3f} c1 {th[3]:.3f} (true beta {json.loads(str(TR["params"]))["beta"]:.3f}); exposure term dropped')
tt = lambda a: torch.as_tensor(a)
XU = tt((U0 * np.sqrt(8)).astype(np.float32)).requires_grad_(); XV = tt((V0 * np.sqrt(8)).astype(np.float32)).requires_grad_()
Cp_t, Yp_t, Up_t, Rp_t, Xp_t = tt(Cp), tt(Yp.astype(np.float32)), tt(Up), tt(Rp), tt(Xp)
yo_t = tt((~Yp.any(1)).astype(np.float32)); cu_t = tt(cu)
Wu_t, Cw_t, Xw_t = tt(Wu), tt(Cwm), tt(Xw)
nU = np.bincount(Up, minlength=NU) + np.bincount(Wu, minlength=NU) + 1.0
nV = np.bincount(Cp.ravel(), minlength=NI) + np.bincount(Cwm.ravel(), minlength=NI) + 1.0
eU = tt((EPS0 / nU).astype(np.float32))[:, None]; eV = tt((EPS0 / nV).astype(np.float32))[:, None]
def logpost():
    u = XU / XU.norm(dim=1, keepdim=True); v = XV / XV.norm(dim=1, keepdim=True)
    z = P['beta'] * torch.einsum('nd,nkd->nk', u[Up_t], v[Cp_t]) + Xp_t + P['gamma'] * Rp_t
    zz = torch.cat([z, cu_t[Up_t][:, None]], 1); yy = torch.cat([Yp_t, yo_t[:, None]], 1)
    ll = (torch.log_softmax(zz, 1) * yy).sum()
    zw = P['beta'] * torch.einsum('nd,nkd->nk', u[Wu_t], v[Cw_t]) + Xw_t
    ll = ll + torch.log_softmax(zw, 1)[:, 0].sum()
    return ll - 0.5 * ((XU ** 2).sum() + (XV ** 2).sum()), ll
Vt, Ut = TR['V'], TR['U']; nclk = np.bincount(key % NI, minlength=NI); nuc = np.bincount(key // NI, minlength=NU)
def cosr(Vm, Um):   # gauge: the likelihood is rotation-invariant; map the 8-D frame onto the truth by LS on items >= 31 clicks
    g_ = nclk >= 31; A_ = np.linalg.lstsq(unit(Vm)[g_], Vt[g_], rcond=None)[0]
    c = (unit(unit(Vm) @ A_) * Vt).sum(1); cu_ = (unit(unit(Um) @ A_) * Ut).sum(1)
    return ' '.join(f'{c[(nclk >= a) & (nclk <= b)].mean():.4f}' for a, b in ((1, 10), (11, 30), (31, 10**9))) + ' | users ' + \
           ' '.join(f'{cu_[(nuc >= a) & (nuc <= b)].mean():.4f}' for a, b in ((1, 5), (6, 20), (21, 10**9)))
log(f'init cos-to-truth items 1-10/11-30/31+: {cosr(V0, U0)}')
SU, SV = [], []; mU = np.zeros((NU, 8)); mV = np.zeros((NI, 8)); ns = 0
for it in range(BURN + STEPS):
    lp, ll = logpost(); gU, gV = torch.autograd.grad(lp, [XU, XV])
    with torch.no_grad():
        NZ_ = float(os.environ.get('NOISE', 1)); XU += eU * gU + NZ_ * torch.sqrt(2 * eU) * torch.randn_like(XU); XV += eV * gV + NZ_ * torch.sqrt(2 * eV) * torch.randn_like(XV)   # NOISE=0: MAP ascent
    if it >= BURN:
        u = unit(XU.detach().numpy().astype(np.float64)); v = unit(XV.detach().numpy().astype(np.float64)); mU += u; mV += v; ns += 1
        if (it - BURN) % THIN == 0: SU.append(u.astype(np.float16)); SV.append(v.astype(np.float16))
    if it % 50 == 0 or it == BURN + STEPS - 1:
        cur = (unit(XV.detach().numpy().astype(np.float64)), unit(XU.detach().numpy().astype(np.float64)))
        log(f'it {it}: loglik {float(ll):.1f} | current sample cos {cosr(cur[0], cur[1])}' + (f' | running mean cos {cosr(mV, mU)}' if ns else ''))
np.savez(os.environ.get('OUTS', 'work_c5/r23_samples.npz'), U=np.stack(SU), V=np.stack(SV), mU=(mU / ns).astype(np.float32), mV=(mV / ns).astype(np.float32))
log(f'saved {len(SU)} samples; posterior-mean cos items/users: {cosr(mV, mU)}')
