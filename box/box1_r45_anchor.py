# box1 R45-ANCHORED (Marsellus 11:47): magpie's mg_r45_langevin_real.py + a vMF anchor prior on each item direction centred on the
# init (R25): log p += kappa_i * (v_i . V0_i), kappa_i = ANCHOR_K0 * (1 + n_clicks_i), n_clicks_i = distinct click cells < CUT.
# ANCHOR_K0=0 reproduces the original exactly. Everything else unchanged.
# R45 REAL-DATA LANGEVIN (magpie, 3 Nov): mg_r23_langevin.py PARAMS=est on REAL data at cutoff CUT (default day 4).
# Nothing from any truth. Data < CUT only:
#   logged slates of events < CUT (11-way with outside option; repeat flag from the event's own history)
#   warm-up = slate-less logged clicks (history click cells < CUT that are not slate clicks < CUT), each a forced choice vs
#   9 companions drawn from the user's own pre-CUT impression rows (R10 umix; global impression rate if the user has none)
# Params (est): beta, gamma, outside c0 + c1 * logit(user no-click rate < CUT) by ML on events < CUT at the init point;
# no exposure term. Init: VINIT (8-D item vectors at CUT, e.g. the R25 file) + Rocchio users over clicks < CUT.
# Sampler: preconditioned unadjusted Langevin as R23 (u = x/|x|, prior x ~ N(0, I)). NOISE=0 = MAP ascent; rows are then
# renormalised to |x| = sqrt(8) each step (fixes box4's zero-vector NaN for users without data).
# Output OUTS (npz): U, V (float16 samples), mU, mV (sample means), params (beta, gamma, c0, c1), cut.
#   DATA_DIR=data CUT=1737676800 VINIT=<r25 c4 npy> PARAMS=est BURN=1500 STEPS=6000 THIN=60 EPS0=0.1 OUTS=r45_c4.npz python tools/loop/mg_r45_langevin_real.py
import os, sys, time, numpy as np, torch
from scipy.optimize import minimize
sys.path.insert(0, 'tools/loop')
from mg_c4_twin3_common import C4, NU, NI, unit, user_sum, rep_flags
t0 = time.time()
def log(*a): print(f'[{time.time() - t0:5.0f}s]', *a, flush=True)
torch.set_num_threads(int(os.environ.get('NT', 8))); torch.manual_seed(int(os.environ.get('SEED', 0))); rng = np.random.default_rng(int(os.environ.get('SEED', 0)))
BURN = int(os.environ.get('BURN', 1500)); STEPS = int(os.environ.get('STEPS', 6000)); THIN = int(os.environ.get('THIN', 60))
EPS0 = float(os.environ.get('EPS0', 0.1)); NZ_ = float(os.environ.get('NOISE', 1)); CUT = int(os.environ.get('CUT', C4))
D_ = os.environ.get('DATA_DIR', 'data'); T = np.load(f'{D_}/train.npz')
o = np.argsort(T['r_ev'], kind='stable'); C = T['r_item'][o].reshape(-1, 10).astype(np.int64); Y = T['r_click'][o].reshape(-1, 10).astype(bool)
assert (T['r_ev'][o].reshape(-1, 10) == np.arange(len(T['e_ts']))[:, None]).all()
eu = T['e_user'].astype(np.int64); ets = T['e_ts']; hoff = T['h_off']; hitem = T['h_item'].astype(np.int64); hts = T['h_ts']
REP, _ = rep_flags(C, hoff, hitem)
pre = np.flatnonzero(ets < CUT); Cp, Yp, Up = C[pre], Y[pre], eu[pre]; Rp = REP[pre].astype(np.float32)
# clicks < CUT and warm-up pseudo-choices
hu = np.repeat(eu, np.diff(hoff)); hk = hts < CUT
slate_clk = np.unique(np.repeat(Up, 10)[Yp.ravel()] * NI + Cp[Yp]); hist_clk = np.unique(hu[hk] * NI + hitem[hk])
key = np.union1d(slate_clk, hist_clk); warm = hist_clk[~np.isin(hist_clk, slate_clk)]; Wu, wclk = warm // NI, warm % NI
iu = np.repeat(Up, 10); ii = Cp.ravel(); oo = np.argsort(iu, kind='stable'); iu, ii = iu[oo], ii[oo]
up = np.searchsorted(iu, np.arange(NU + 1)); ni_u = np.diff(up)
imp = np.bincount(ii, minlength=NI).astype(float)
dr = (rng.random((len(Wu), 9)) * np.maximum(ni_u[Wu], 1)[:, None]).astype(np.int64)
comp = np.where((ni_u[Wu] > 0)[:, None], ii[np.minimum(up[Wu][:, None] + dr, len(ii) - 1)], rng.choice(NI, size=(len(Wu), 9), p=imp / imp.sum()))
Cwm = np.c_[wclk, comp]
log(f'CUT {CUT}: events {len(pre):,} (has-click {Yp.any(1).mean():.4f}); click cells {len(key):,}; warm-up choices {len(Wu):,}')
V0 = unit(np.load(os.environ['VINIT']).astype(np.float64)); assert V0.shape == (NI, 8), V0.shape
U0 = unit(user_sum(key // NI, key % NI, V0)); bad = np.linalg.norm(U0, axis=1) < 0.5
U0[bad] = unit(rng.standard_normal((bad.sum(), 8)))
_n = np.bincount(Up, minlength=NU).astype(float); _k = np.bincount(Up, weights=~Yp.any(1), minlength=NU)
_r0 = _k.sum() / _n.sum(); _rt = (_k + 5 * _r0) / (_n + 5); chat = np.log(_rt / (1 - _rt))
F0 = np.einsum('nd,nkd->nk', U0[Up], V0[Cp]); yo = (~Yp.any(1)).astype(float)
def nll_(th):
    z = th[0] * F0 + th[1] * Rp; z0 = th[2] + th[3] * chat[Up]; m = np.maximum(z.max(1), z0)
    return -((z * Yp).sum(1) + z0 * yo - (m + np.log(np.exp(z - m[:, None]).sum(1) + np.exp(z0 - m)))).mean()
th = minimize(nll_, np.array([5.0, 0.3, 1.0, 1.0]), method='L-BFGS-B').x; beta, gamma = float(th[0]), float(th[1])
cu = (th[2] + th[3] * chat).astype(np.float32)
log(f'est params: beta {th[0]:.3f} gamma {th[1]:.3f} c0 {th[2]:.3f} c1 {th[3]:.3f}; no-data users {bad.sum():,}')
tt = lambda a: torch.as_tensor(a)
XU = tt((U0 * np.sqrt(8)).astype(np.float32)).requires_grad_(); XV = tt((V0 * np.sqrt(8)).astype(np.float32)).requires_grad_()
Cp_t, Yp_t, Up_t, Rp_t = tt(Cp), tt(Yp.astype(np.float32)), tt(Up), tt(Rp)
yo_t = tt((~Yp.any(1)).astype(np.float32)); cu_t = tt(cu); Wu_t, Cw_t = tt(Wu), tt(Cwm)
nU = np.bincount(Up, minlength=NU) + np.bincount(Wu, minlength=NU) + 1.0
nV = np.bincount(Cp.ravel(), minlength=NI) + np.bincount(Cwm.ravel(), minlength=NI) + 1.0
K0_ = float(os.environ.get('ANCHOR_K0', 0)); KAP = tt((K0_ * (1 + np.bincount(key % NI, minlength=NI))).astype(np.float32)); V0_t = tt(V0.astype(np.float32))
log(f'anchor k0 {K0_}: kappa median {float(KAP.median()):.1f} max {float(KAP.max()):.1f}')
eU = tt((EPS0 / nU).astype(np.float32))[:, None]; eV = tt((EPS0 / nV).astype(np.float32))[:, None]
SB_ = float(os.environ.get('ITEMB_S', 0)); XB = torch.zeros(NI, requires_grad=True); eB = tt((EPS0 / nV).astype(np.float32))   # R110(b): item intercepts
log(f'item intercepts: prior sd {SB_} (0 = off)')
def logpost():
    u = XU / XU.norm(dim=1, keepdim=True).clamp(min=1e-6); v = XV / XV.norm(dim=1, keepdim=True).clamp(min=1e-6)
    z = beta * torch.einsum('nd,nkd->nk', u[Up_t], v[Cp_t]) + gamma * Rp_t + (XB[Cp_t] if SB_ > 0 else 0)
    zz = torch.cat([z, cu_t[Up_t][:, None]], 1); yy = torch.cat([Yp_t, yo_t[:, None]], 1)
    ll = (torch.log_softmax(zz, 1) * yy).sum() + torch.log_softmax(beta * torch.einsum('nd,nkd->nk', u[Wu_t], v[Cw_t]) + (XB[Cw_t] if SB_ > 0 else 0), 1)[:, 0].sum()
    pb = -0.5 * (XB ** 2).sum() / SB_ ** 2 if SB_ > 0 else 0.0
    return ll - 0.5 * ((XU ** 2).sum() + (XV ** 2).sum()) + (KAP * (v * V0_t).sum(1)).sum() + pb, ll
SU, SV = [], []; mU = np.zeros((NU, 8)); mV = np.zeros((NI, 8)); ns = 0
for it in range(BURN + STEPS):
    lp, ll = logpost(); grads = torch.autograd.grad(lp, [XU, XV] + ([XB] if SB_ > 0 else [])); gU, gV = grads[0], grads[1]
    with torch.no_grad():
        XU += eU * gU + NZ_ * torch.sqrt(2 * eU) * torch.randn_like(XU); XV += eV * gV + NZ_ * torch.sqrt(2 * eV) * torch.randn_like(XV)
        if SB_ > 0:
            XB += eB * grads[2] + NZ_ * torch.sqrt(2 * eB) * torch.randn_like(XB); XB -= XB.mean()   # centred (sum 0)
        if NZ_ == 0:   # MAP: directions only; keep |x| = sqrt(8) so no-data rows never collapse to zero
            XU.mul_(np.sqrt(8) / XU.norm(dim=1, keepdim=True).clamp(min=1e-6)); XV.mul_(np.sqrt(8) / XV.norm(dim=1, keepdim=True).clamp(min=1e-6))
    if it >= BURN:
        u = unit(XU.detach().numpy().astype(np.float64)); v = unit(XV.detach().numpy().astype(np.float64)); mU += u; mV += v; ns += 1
        if (it - BURN) % THIN == 0: SU.append(u.astype(np.float16)); SV.append(v.astype(np.float16))
    if it % 100 == 0 or it == BURN + STEPS - 1:
        log(f'it {it}: loglik {float(ll.detach()):.1f} | sd(b) {float(XB.detach().std()):.3f} | cos(V, init) {float((unit(XV.detach().numpy().astype(np.float64)) * V0).sum(1).mean()):.4f}')
np.savez(os.environ.get('OUTS', 'work_c5/r45_samples.npz'), U=np.stack(SU), V=np.stack(SV), mU=unit(mU / ns).astype(np.float32),
         mV=unit(mV / ns).astype(np.float32), B=XB.detach().numpy().astype(np.float32), params=np.array([beta, gamma, th[2], th[3]]), cut=CUT)
log(f'saved {len(SU)} samples (NaN check U {int(np.isnan(np.stack(SU).astype(float)).sum())} V {int(np.isnan(np.stack(SV).astype(float)).sum())})')
