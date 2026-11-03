# box1 R49 (Marsellus 12:3x): RAO-BLACKWELLISED USER PREDICTIVE with V FIXED at the init (R25). Data loading + est params = magpie's
# mg_r45_langevin_real.py (copied verbatim up to the sampler). Per user: M vMF proposals around the Rocchio u (kappa = K0 + K1*n_u,
# capped KMAX), self-normalised importance weights = MNL loglik of the user's pre-CUT slates (11-way, outside c_u) + warm-up choices
# (uniform prior on S^7 / vMF proposal density); then S=100 importance-resampled u per user -> samples npz in the R45 format
# (U samples, V = the fixed init repeated) so tools/loop/mg_r45_score.py scores it unchanged (PP arms = RB user predictive).
#   DATA_DIR=data CUT=1737676800 VINIT=<r25 npy> M=1000 OUTS=box/work/r49/r49_c4.npz python box/box1_r49_rb.py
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

M = int(os.environ.get('M', 1000)); S = 100; K0 = float(os.environ.get('K0', 4)); K1 = float(os.environ.get('K1', 1.0)); KMAX = float(os.environ.get('KMAX', 300))
nclk = np.bincount(key // NI, minlength=NU).astype(float); kap = np.minimum(K0 + K1 * nclk, KMAX)
mu = U0.copy(); D8 = 8
def vmf(mu, kap, n, g):   # Wood (1994) sampler on S^{p-1}, p = 8; mu (N,8), kap (N,) -> (n, N, 8)
    N = len(mu); p = D8; b = (-2 * kap + np.sqrt(4 * kap ** 2 + (p - 1) ** 2)) / (p - 1); x0 = (1 - b) / (1 + b); c = kap * x0 + (p - 1) * np.log(1 - x0 ** 2)
    W = np.empty((n, N)); todo = np.ones((n, N), bool)
    while todo.any():
        Z = g.beta((p - 1) / 2, (p - 1) / 2, size=todo.sum()); Ub = g.random(todo.sum())
        bb = np.broadcast_to(b, (n, N))[todo]; xx = np.broadcast_to(x0, (n, N))[todo]; cc = np.broadcast_to(c, (n, N))[todo]; kk = np.broadcast_to(kap, (n, N))[todo]
        w = (1 - (1 + bb) * Z) / (1 - (1 - bb) * Z); ok = kk * w + (p - 1) * np.log(1 - xx * w) - cc >= np.log(Ub)
        idx = np.flatnonzero(todo.ravel())[ok]; W.ravel()[idx] = w[ok]; todo.ravel()[idx] = False
    V_ = g.standard_normal((n, N, p)); V_ -= (V_ * mu[None]).sum(-1, keepdims=True) * mu[None]; V_ = unit(V_)
    return W[..., None] * mu[None] + np.sqrt(np.maximum(1 - W ** 2, 0))[..., None] * V_
g = np.random.default_rng(int(os.environ.get('SEED', 0)))
Vt = torch.as_tensor(V0.astype(np.float32)); Cp_t = torch.as_tensor(Cp); Yp_t = torch.as_tensor(Yp.astype(np.float32)); Rp_t = torch.as_tensor(Rp)
Up_t = torch.as_tensor(Up); yo_t = torch.as_tensor((~Yp.any(1)).astype(np.float32)); cu_t = torch.as_tensor(cu)
Wu_t = torch.as_tensor(Wu); Cw_t = torch.as_tensor(Cwm)
VC = torch.einsum('nkd->nkd', Vt[Cp_t]); VW = Vt[Cw_t]     # (events,10,8), (warm,10,8)
B = 50; logw = np.zeros((M, NU), np.float32); props = np.zeros((M, NU, 8), np.float16)
for m0 in range(0, M, B):
    P = vmf(mu, kap, B, g).astype(np.float32); props[m0:m0 + B] = P.astype(np.float16); Pt = torch.as_tensor(P)
    with torch.no_grad():
        ll = torch.zeros(B, NU)
        for j in range(B):
            u = Pt[j]
            z = beta * torch.einsum('nd,nkd->nk', u[Up_t], VC) + gamma * Rp_t
            zz = torch.cat([z, cu_t[Up_t][:, None]], 1); yy = torch.cat([Yp_t, yo_t[:, None]], 1)
            le = (torch.log_softmax(zz, 1) * yy).sum(1)
            lw = torch.log_softmax(beta * torch.einsum('nd,nkd->nk', u[Wu_t], VW), 1)[:, 0]
            ll[j].index_add_(0, Up_t, le); ll[j].index_add_(0, Wu_t, lw)
    logq = (P * mu[None]).sum(-1) * kap[None]          # vMF log density up to a per-user constant (cancels in self-normalisation)
    logw[m0:m0 + B] = ll.numpy() - logq
    log(f'proposals {m0 + B}/{M}')
lw_ = logw - logw.max(0, keepdims=True); w = np.exp(lw_); w /= w.sum(0, keepdims=True); ess = 1 / (w ** 2).sum(0)
log(f'ESS median {np.median(ess):.1f}, p10 {np.percentile(ess, 10):.1f}, p90 {np.percentile(ess, 90):.1f}; kappa median {np.median(kap):.1f}')
cw = np.cumsum(w, 0); r = (np.arange(S)[:, None] + g.random((1, NU))) / S         # systematic resampling per user
idx = np.minimum((cw[None, :, :] < r[:, None, :]).sum(1), M - 1)                    # (S, NU)
SU = props[idx, np.arange(NU)[None, :]].astype(np.float32); SU = unit(SU)
mU_ = unit((w[..., None] * props.astype(np.float32)).sum(0))
cosm = (mU_ * U0).sum(1); log(f'cos(E[u], Rocchio) median {np.median(cosm):.4f} p10 {np.percentile(cosm, 10):.4f}')
np.savez(os.environ['OUTS'], U=SU.astype(np.float16), V=np.repeat(V0.astype(np.float16)[None], S, 0), mU=mU_.astype(np.float32),
         mV=V0.astype(np.float32), params=np.array([beta, gamma, th[2], th[3]]), cut=CUT, ess=ess.astype(np.float32))
log('saved', os.environ['OUTS'])
