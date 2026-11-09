# box4 R53 step 2 (from box4 R38 real MML): FIXED likelihood, ARM=T (per-user temperature beta*exp(t*lu_u), lu = centred log1p(n events+warm))
# or ARM=TB (T + item bias b*log1p(pre-CUT clicks_i), centred); t, b learnable (init 0) jointly with V. ARM=plain = R38.
# Was: box4 R38 step 2: MML items on REAL data at CUT. Lines up to the est-param fit are VERBATIM tools/loop/mg_r45_langevin_real.py @ claude-dev
# (magpie: sorted slates, history repeat flags, slate-less warm-ups vs own-impression companions, est beta/gamma/c0/c1, VINIT + Rocchio).
# The Langevin loop is replaced by box4 R38 MML (users integrated out by S vMF importance samples per user, see box/box4_r38_mml.py).
# Pre-registered EPOCHS=3 (twin peak 3-4); epochs 2/4 saved only as diagnostics. Saves unit V and V with VINIT row norms (R25 norms kept).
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
# ---------------- box4 R38 MML (replaces the Langevin loop) ----------------
from scipy.special import gammaln, ive
S = int(os.environ.get('S', 128)); EPOCHS = int(os.environ.get('EPOCHS', 4)); LR = float(os.environ.get('LR', 0.01))
KS = float(os.environ.get('KS', 2.0)); UB = int(os.environ.get('UB', 3000)); D = 8
ARM = os.environ.get('ARM', 'TB'); OUTD = os.environ.get('OUTD', 'box/work/box4_r53'); os.makedirs(OUTD, exist_ok=True)
NORM0 = np.linalg.norm(np.load(os.environ['VINIT']).astype(np.float64), axis=1)
def rocchio(V):
    U = np.zeros((NU, D)); np.add.at(U, key // NI, V[key % NI]); n = np.linalg.norm(U, axis=1)
    U = U / np.maximum(n, 1e-12)[:, None]; U[n < 1e-9] = unit(rng.standard_normal((int((n < 1e-9).sum()), D))); return U
so = np.argsort(Up, kind='stable'); wsrt = np.argsort(Wu, kind='stable')
ue_off = np.r_[0, np.cumsum(np.bincount(Up, minlength=NU))]; uw_off = np.r_[0, np.cumsum(np.bincount(Wu, minlength=NU))]
nev = np.bincount(Up, minlength=NU) + np.bincount(Wu, minlength=NU); kap = np.clip(KS * nev, 4.0, 400.0)
LOG_AREA = np.log(2) + (D / 2) * np.log(np.pi) - gammaln(D / 2)
def log_cvmf(k):
    nu = D / 2 - 1; return nu * np.log(k) - (D / 2) * np.log(2 * np.pi) - (np.log(ive(nu, k)) + k)
def vmf_sample(mu, k, s):
    b = len(mu); p = D; kk = np.repeat(k, s)
    bb = (-2 * kk + np.sqrt(4 * kk ** 2 + (p - 1) ** 2)) / (p - 1); x0 = (1 - bb) / (1 + bb); c = kk * x0 + (p - 1) * np.log(1 - x0 ** 2)
    w = np.empty(b * s); todo = np.arange(b * s)
    while len(todo):
        z = rng.beta((p - 1) / 2, (p - 1) / 2, len(todo)); ww = (1 - (1 + bb[todo]) * z) / (1 - (1 - bb[todo]) * z)
        ok = kk[todo] * ww + (p - 1) * np.log(1 - x0[todo] * ww) - c[todo] >= np.log(rng.random(len(todo)))
        w[todo[ok]] = ww[ok]; todo = todo[~ok]
    m = np.repeat(mu, s, 0); g = rng.standard_normal((b * s, p)); g -= (g * m).sum(1, keepdims=True) * m; g = unit(g)
    return (w[:, None] * m + np.sqrt(np.clip(1 - w ** 2, 0, None))[:, None] * g).reshape(b, s, p)
nclk = np.bincount(key % NI, minlength=NI)
def drift(Vm):
    c = (unit(Vm) * V0).sum(1); return ' '.join(f'{c[(nclk >= a) & (nclk <= b)].mean():.4f}' for a, b in ((1, 10), (11, 30), (31, 10**9)))
tt = lambda a: torch.as_tensor(a)
XV = tt(V0.astype(np.float32)).clone().requires_grad_()
tpar = torch.zeros(1, requires_grad=True); bpar = torch.zeros(1, requires_grad=True)
opt = torch.optim.Adam([{'params': [XV], 'lr': LR}, {'params': [tpar, bpar], 'lr': 0.02}])
lu_np = np.log1p(nev.astype(np.float64)); lu_np -= lu_np[nev > 0].mean(); lu_t = tt(lu_np.astype(np.float32))
li_np = np.log1p(nclk.astype(np.float64)); li_np -= li_np[Cp.ravel()].mean(); li_t = tt(li_np.astype(np.float32))
useT, useB = ARM in ('T', 'TB'), ARM == 'TB'
Cp_t, Yp_t, Rp_t = tt(Cp), tt(np.c_[Yp, ~Yp.any(1)].astype(np.float32)), tt(Rp); cu_t = tt(cu); Cw_t = tt(Cwm)
users = np.flatnonzero(nev > 0)
for ep in range(EPOCHS):
    Vcur = unit(XV.detach().numpy().astype(np.float64)); mu = rocchio(Vcur); perm = rng.permutation(users); tot, ess_all = 0.0, []
    for b0 in range(0, len(perm), UB):
        bu = np.sort(perm[b0:b0 + UB]); us = vmf_sample(mu[bu], kap[bu], S)
        logw = -LOG_AREA - (log_cvmf(kap[bu])[:, None] + kap[bu][:, None] * np.einsum('bsd,bd->bs', us, mu[bu]))
        loc = np.full(NU, -1); loc[bu] = np.arange(len(bu))
        ei = np.concatenate([so[ue_off[u]:ue_off[u + 1]] for u in bu]); wi = np.concatenate([wsrt[uw_off[u]:uw_off[u + 1]] for u in bu])
        V = XV / XV.norm(dim=1, keepdim=True); Us = tt(us.astype(np.float32)); le = tt(loc[Up[ei]])
        ue_t = tt(Up[ei]); sc = beta * torch.exp(tpar * lu_t[ue_t]) if useT else beta * torch.ones(len(ei))
        z = sc[:, None, None] * torch.einsum('esd,ekd->esk', Us[le], V[Cp_t[ei]]) + gamma * Rp_t[ei][:, None, :]
        if useB: z = z + (bpar * li_t[Cp_t[ei]])[:, None, :]
        z = torch.cat([z, cu_t[tt(Up[ei])][:, None, None].expand(-1, S, 1)], 2)
        lle = (torch.log_softmax(z, 2) * Yp_t[ei][:, None, :]).sum(2)
        lw = tt(loc[Wu[wi]]); scw = beta * torch.exp(tpar * lu_t[tt(Wu[wi])]) if useT else beta * torch.ones(len(wi))
        zw = scw[:, None, None] * torch.einsum('wsd,wkd->wsk', Us[lw], V[Cw_t[wi]])
        if useB: zw = zw + (bpar * li_t[Cw_t[wi]])[:, None, :]
        llw = torch.log_softmax(zw, 2)[:, :, 0]
        L = torch.zeros(len(bu), S).index_add(0, le, lle).index_add(0, lw, llw)
        a = L + tt(logw.astype(np.float32)); lm = torch.logsumexp(a, 1) - np.log(S)
        loss = -lm.sum() / len(users); opt.zero_grad(); loss.backward(); opt.step()
        with torch.no_grad():
            ess_all.append((1.0 / (torch.softmax(a, 1) ** 2).sum(1)).numpy()); tot += float(lm.sum())
    ess = np.concatenate(ess_all); Vf = unit(XV.detach().numpy().astype(np.float64))
    log(f'epoch {ep + 1}: marginal loglik {tot:.1f} | ESS median {np.median(ess):.1f} p10 {np.percentile(ess, 10):.1f} | cos(V, VINIT) by clicks {drift(Vf)} | {ARM} t {float(tpar):+.4f} b {float(bpar):+.4f}')
    np.save(f'{OUTD}/r53_{ARM}_c{CUT}_ep{ep + 1}.npy', (Vf * NORM0[:, None]).astype(np.float32))
log(f'saved ep1..{EPOCHS} (VINIT row norms) to {OUTD}')
