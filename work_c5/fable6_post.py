# FABLE6 screen (magpie, laptop stand-in): variants of the f24 user-taste posterior predictive, re-implementing
# tools/loop/mg_r101_f24pp.py (read-only there) with BUA 0.3 / JBUA 0.15 (the current best) as the reference.
# Arms (env ARMS, comma list):
#   ref        : reproduction of r101_f24_b14_bua0.3_jbua0.15_va.npy (same rng order -> identical column)
#   predonly   : beta_u in the predictive only (posterior at beta 14)      } channel split of the BUA gain
#   postonly   : beta_u in the IS posterior only (predictive at beta 14)   }
#   unorm      : beta_u *= |U_MAP| (the joint fit's ball-projected norm; < 1 only for heavy users)
#   vem<n>     : n EM-style sweeps: V step against POSTERIOR-MEAN users (length = resultant, shrinks uncertain users),
#                then U step, Laplace, IS; predictive with the new (U, V). VKEEP=1 keeps |V| < 1 inside the predictive.
# Outputs work_c5/fable6_<arm>_va.npy + the stand-in select {0,1} / confirm {2,3} vs the reference.
import os, time, numpy as np, torch
from sklearn.metrics import roc_auc_score as AUC
from scipy.stats import norm, rankdata
t0 = time.time()
def say(*a): print(f'[{time.time() - t0:5.0f}s]', *a, flush=True)
torch.set_num_threads(int(os.environ.get('NT', 8)))
T0, DAY = 1737331200, 86400; C4 = T0 + 4 * DAY; NU, NI = 54456, 50000
B = 14.0; C = 3.5; K = 96; KS = 0.7; BUA = 0.3; JBUA = 0.15; D = 8
T = np.load('data/train.npz'); T = {k: T[k] for k in T.files}
o = np.argsort(T['r_ev'], kind='stable'); cand = T['r_item'][o].reshape(-1, 10); yev = T['r_click'][o].reshape(-1, 10)
pe = np.flatnonzero(T['e_ts'] < C4)
eu_np = T['e_user'][pe].astype(np.int64); so = np.argsort(eu_np, kind='stable'); pe = pe[so]; eu_np = eu_np[so]
eu = torch.from_numpy(eu_np); Ce = torch.from_numpy(cand[pe].astype(np.int64)); Ye = torch.from_numpy(yev[pe].astype(np.float32)); Cf = Ce.reshape(-1)
hu = np.repeat(T['e_user'].astype(np.int64), np.diff(T['h_off'])); m = T['h_ts'] < T0
k = np.unique((hu[m] * NI + T['h_item'][m]) * (1 << 22) + (T['h_ts'][m] - T0 + 30 * DAY) // 60)
wu = torch.from_numpy(k // (NI * (1 << 22))); wi = torch.from_numpy((k // (1 << 22)) % NI)
nev = torch.bincount(eu, minlength=NU).float(); nimp = torch.bincount(Cf, minlength=NI).float(); nwarm = torch.bincount(wu, minlength=NU).float()
_zj = np.log1p((nev + nwarm).numpy()); _zj = (_zj - _zj.mean()) / _zj.std(); Bj = torch.from_numpy((B * np.exp(JBUA * _zj)).astype(np.float32))
Bu = torch.from_numpy((B * np.exp(BUA * _zj)).astype(np.float32)); B14 = torch.full((NU,), B)
zc = np.load('work_c5/r101/joint_b14_jbua0.15.npz'); U0 = torch.from_numpy(zc['U']); V0 = torch.from_numpy(zc['V'])
Lu = Bj ** 2 * (0.5 * nev + 1e-3); Li = B ** 2 * (0.25 * nimp + 1e-3)
def probs(U, V):
    z = Bj[eu][:, None] * torch.einsum('ed,ekd->ek', U[eu], V[Ce]); lse = torch.logsumexp(torch.cat([z, torch.full((len(z), 1), C)], 1), 1)
    return torch.exp(z - lse[:, None])
def step(U, V, which, iters=150):
    X = (U if which == 'u' else V).clone(); Xp = X.clone(); tk = 1.0
    for _ in range(iters):
        tn = (1 + (1 + 4 * tk * tk) ** 0.5) / 2; Yb = X + ((tk - 1) / tn) * (X - Xp); tk = tn
        Uc, Vc = (Yb, V) if which == 'u' else (U, Yb); r = Ye - probs(Uc, Vc)
        if which == 'u':
            g = Bj[:, None] * (torch.zeros(NU, 8).index_add_(0, eu, (r[:, :, None] * Vc[Ce]).sum(1)) + torch.zeros(NU, 8).index_add_(0, wu, Vc[wi])); Xn = Yb + g / Lu[:, None]
        else:
            g = torch.zeros(NI, 8).index_add_(0, Cf, (r[:, :, None] * (Bj[eu][:, None] * Uc[eu])[:, None, :]).reshape(-1, 8)) + torch.zeros(NI, 8).index_add_(0, wi, Bj[wu][:, None] * Uc[wu]); Xn = Yb + g / Li[:, None]
        Xn = Xn / torch.clamp(Xn.norm(dim=1, keepdim=True), min=1.0); Xp, X = X, Xn
    return X
PZ = np.load('C:/Users/luka/magpie_pool/pool_r6_rg.npz'); ri = PZ['va_rowidx']; y = PZ['y_va'].astype(int); N = len(y)
tu = T['r_user'][ri].astype(np.int64); ti = T['r_item'][ri].astype(np.int64); eu_v = tu[::10]
eoff = np.searchsorted(eu_np, np.arange(NU + 1))

def vmf(rng, mu_b, kap_b, n):
    d = 8; mm = len(kap_b); kk = np.repeat(kap_b, n); bq = (-2 * kk + np.sqrt(4 * kk ** 2 + (d - 1) ** 2)) / (d - 1)
    x0 = (1 - bq) / (1 + bq); c0 = kk * x0 + (d - 1) * np.log(1 - x0 ** 2); w = np.empty(len(kk)); todo = np.arange(len(kk))
    while len(todo):
        zb = rng.beta((d - 1) / 2, (d - 1) / 2, len(todo)); ww = (1 - (1 + bq[todo]) * zb) / (1 - (1 - bq[todo]) * zb)
        acc = kk[todo] * ww + (d - 1) * np.log(1 - x0[todo] * ww) - c0[todo] >= np.log(rng.random(len(todo))); w[todo[acc]] = ww[acc]; todo = todo[~acc]
    M = np.repeat(mu_b, n, 0); v = rng.standard_normal((len(kk), d)); v -= (v * M).sum(1, keepdims=True) * M; v /= np.linalg.norm(v, axis=1, keepdims=True)
    return (w[:, None] * M + np.sqrt(np.clip(1 - w ** 2, 0, None))[:, None] * v).reshape(mm, n, d).astype(np.float32)

def prep(U, V):
    """MAP direction mu (random for users without evidence; same rng order as the tool) + Laplace kappa; returns rng too."""
    V = V / V.norm(dim=1, keepdim=True).clamp(min=1e-9)
    Un = U.numpy() / (np.linalg.norm(U.numpy(), axis=1, keepdims=True) + 1e-9); nod = np.linalg.norm(U.numpy(), axis=1) < 1e-6
    rng = np.random.default_rng(0); mu_np = Un.copy(); mu_np[nod] = rng.standard_normal((nod.sum(), 8)); mu_np /= np.linalg.norm(mu_np, axis=1, keepdims=True); mu = torch.from_numpy(mu_np.astype(np.float32))
    Sw = torch.zeros(NU, 8).index_add_(0, wu, V[wi])
    z = B * torch.einsum('ed,ekd->ek', mu[eu], V[Ce]); lse = torch.logsumexp(torch.cat([z, torch.full((len(z), 1), C)], 1), 1); p = torch.exp(z - lse[:, None]); Vc = V[Ce]
    g = B * torch.zeros(NU, 8).index_add_(0, eu, ((Ye - p)[:, :, None] * Vc).sum(1)) + B * Sw; mvec = (p[:, :, None] * Vc).sum(1)
    trH = B ** 2 * torch.zeros(NU).index_add_(0, eu, (p * (Vc ** 2).sum(2)).sum(1) - (mvec ** 2).sum(1))
    kap = np.clip(((g * mu).sum(1) + trH / 8).numpy(), 0.5, None) * KS
    return rng, mu_np, mu, kap, Sw

EPS = float(os.environ.get('EPS', 0)); ZIA = float(os.environ.get('ZIA', 0))
def fit_itemb(U, V, lam=1.0, iters=100):
    """item intercepts b_i in z_ik = beta_u u.v_i + b_i, U, V fixed (convex; FISTA, step 1/(0.25 nimp + lam)); prior b ~ N(0, 1/lam)."""
    Vn = V / V.norm(dim=1, keepdim=True).clamp(min=1e-9); z0 = Bj[eu][:, None] * torch.einsum('ed,ekd->ek', U[eu], Vn[Ce]); L = 0.25 * nimp + lam
    b = torch.zeros(NI); bp = b.clone(); tk = 1.0
    for _ in range(iters):
        tn = (1 + (1 + 4 * tk * tk) ** 0.5) / 2; Yb = b + ((tk - 1) / tn) * (b - bp); tk = tn
        z = z0 + Yb[Ce]; p = torch.exp(z - torch.logsumexp(torch.cat([z, torch.full((len(z), 1), C)], 1), 1)[:, None])
        g = torch.zeros(NI).index_add_(0, Cf, (Ye - p).reshape(-1)) - lam * Yb; bp, b = b, Yb + g / L
    z = z0 + b[Ce]; ll = ((Ye * z).sum(1) + (Ye.sum(1) == 0).float() * C - torch.logsumexp(torch.cat([z, torch.full((len(z), 1), C)], 1), 1)).mean()
    ll0 = ((Ye * z0).sum(1) + (Ye.sum(1) == 0).float() * C - torch.logsumexp(torch.cat([z0, torch.full((len(z0), 1), C)], 1), 1)).mean()
    print(f'  item intercepts: sd(b) {b.std():.3f}, quantiles 5/50/95 {np.round(np.percentile(b.numpy(), [5, 50, 95]), 2)}, mean event ll {ll0:.4f} -> {ll:.4f}, corr(b, log1p nimp) {np.corrcoef(b.numpy(), np.log1p(nimp.numpy()))[0, 1]:.3f}', flush=True)
    return b
IB = None   # item intercepts used by posterior()/predictive() when set (torch (NI,)); IBP = use in predictive too
def posterior(rng, mu_np, mu, kap, Sw, V, Bpost, eps=0.0, zia=0.0):
    """IS posterior over u per user under beta_u = Bpost; returns samples, weights.
    eps > 0: eps-contaminated click likelihood P(k|u) = (1-eps) p_k + eps (1-p_0)/10 (robust to noise clicks).
    zia > 0: zero-inflated attention: P(none) = zia + (1-zia) p_0, P(k) = (1-zia) p_k (soft W_ANY)."""
    Us = np.zeros((NU, K, 8), np.float32); Wl = np.zeros((NU, K), np.float32)
    for a in range(0, NU, 3000):
        b_ = min(NU, a + 3000); S = torch.from_numpy(vmf(rng, mu_np[a:b_], kap[a:b_], K))
        e0, e1 = eoff[a], eoff[b_]; lu = torch.from_numpy(eu_np[e0:e1] - a); cs = torch.full((b_ - a, K), C)
        zz = Bpost[a:b_][lu][:, None, None] * torch.einsum('ekd,eid->eki', S[lu], V[Ce[e0:e1]])
        if IB is not None: zz = zz + IB[Ce[e0:e1]][:, None, :]
        l = torch.logsumexp(torch.cat([zz, cs[lu][:, :, None]], 2), 2)
        hz = (Ye[e0:e1].sum(1) > 0).float()[:, None]
        if eps > 0 or zia > 0:
            lpk = (Ye[e0:e1][:, None, :] * zz).sum(2) - l; lp0 = cs[lu] - l; p0 = torch.exp(lp0)
            lpk = torch.log((1 - eps) * torch.exp(lpk) + eps * (1 - p0) / 10 + 1e-30) if eps > 0 else lpk
            if zia > 0: lpk = lpk + np.log(1 - zia); lp0 = torch.log(zia + (1 - zia) * p0)
            lle = hz * lpk + (1 - hz) * lp0
        else:
            lle = (Ye[e0:e1][:, None, :] * zz).sum(2) + (1 - hz) * cs[lu] - l
        ll = torch.zeros(b_ - a, K).index_add_(0, lu, lle) + Bpost[a:b_][:, None] * torch.einsum('nkd,nd->nk', S, Sw[a:b_])
        lq = torch.from_numpy(kap[a:b_].astype(np.float32))[:, None] * torch.einsum('nkd,nd->nk', S, mu[a:b_])
        lw = ll - lq; lw = lw - lw.max(1, keepdim=True).values; w = torch.exp(lw); w = w / w.sum(1, keepdim=True)
        Us[a:b_] = S.numpy(); Wl[a:b_] = w.numpy()
    return Us, Wl

def predictive(Us, Wl, V, Bpred, eps=0.0):
    Vv = V[torch.from_numpy(ti.reshape(-1, 10))]; pred = np.zeros((len(eu_v), 10))
    for a in range(0, len(eu_v), 4000):
        b_ = min(len(eu_v), a + 4000); uu = eu_v[a:b_]; S = torch.from_numpy(Us[uu]); w = torch.from_numpy(Wl[uu])
        zz = Bpred[torch.from_numpy(uu)][:, None, None] * torch.einsum('nkd,nid->nki', S, Vv[a:b_])
        if IB is not None and IBP: zz = zz + IB[torch.from_numpy(ti.reshape(-1, 10)[a:b_])][:, None, :]
        l = torch.logsumexp(torch.cat([zz, torch.full((b_ - a, K, 1), C)], 2), 2); pk = torch.exp(zz - l[:, :, None])
        if eps > 0: pk = (1 - eps) * pk + eps * (1 - torch.exp(C - l))[:, :, None] / 10
        pred[a:b_] = (w[:, :, None] * pk).sum(1).numpy()
    return pred.ravel()
std = lambda v: (v - v.mean()) / (v.std() + 1e-12)
def consistency(U, V):
    """per-user in-sample click consistency at the MAP: mean over click events of log p_MAP(clicked) - log(1/10),
    residualised on [1, log1p nev, log1p nclk, log1p nwarm] -> z (users without clicks get 0 = population)."""
    rng, mu_np, mu, kap, Sw = prep(U, V); Vn = V / V.norm(dim=1, keepdim=True).clamp(min=1e-9)
    z = B * torch.einsum('ed,ekd->ek', mu[eu], Vn[Ce]); l = torch.logsumexp(torch.cat([z, torch.full((len(z), 1), C)], 1), 1)
    lpk = (Ye * z).sum(1) - l + np.log(10); hz = Ye.sum(1) > 0
    s = torch.zeros(NU).index_add_(0, eu[hz], lpk[hz]).numpy(); nc = torch.zeros(NU).index_add_(0, eu[hz], torch.ones(int(hz.sum()))).numpy()
    cons = s / np.maximum(nc, 1); X = np.c_[np.ones(NU), np.log1p(nev.numpy()), np.log1p(nc), np.log1p(nwarm.numpy())]; ok = nc > 0
    beta = np.linalg.lstsq(X[ok], cons[ok], rcond=None)[0]; r = np.where(ok, cons - X @ beta, 0.0); r = (r - r[ok].mean()) / r[ok].std()
    print(f'  consistency: users with clicks {ok.mean():.3f}, raw cons quantiles 10/50/90 {np.round(np.percentile(cons[ok], [10, 50, 90]), 2)}, R2 on evidence {1 - np.var(cons[ok] - X[ok] @ beta) / np.var(cons[ok]):.3f}')
    return r.astype(np.float32)
def column(U, V, Bpost, Bpred, keepV=False, eps=0.0, zia=0.0):
    rng, mu_np, mu, kap, Sw = prep(U, V); Vn = V / V.norm(dim=1, keepdim=True).clamp(min=1e-9); Vp = V if keepV else Vn
    Us, Wl = posterior(rng, mu_np, mu, kap, Sw, Vp, Bpost, eps, zia)
    return std(np.log(predictive(Us, Wl, Vp, Bpred, eps) + 1e-12)), Us, Wl

# stand-in harness
fold = (T['r_ev'][ri].astype(np.int64) * 2654435761 % 2 ** 32) % 4
zb = norm.ppf((rankdata(np.load('audit_dl/combo9/x/combo9_va.npy').astype(float).ravel()) - 0.5) / N)
b0 = zb + 0.02 * np.load('work_c5/r102_bb_val_tau0.npy').astype(float)
GS = (0.06, 0.07, 0.08, 0.09, 0.1, 0.11, 0.12); Sm = np.isin(fold, (0, 1)); Cm = ~Sm
def pick(c): return max((AUC(y[Sm], b0[Sm] + g * c[Sm]), g) for g in GS)
REF = np.load('work_c5/r101/r101_f24_b14_bua0.3_jbua0.15_va.npy').astype(float); rs, gr = pick(REF); rc = AUC(y[Cm], b0[Cm] + gr * REF[Cm])
F1 = np.load('work_c5/r101/r101_f24_b14_va.npy').astype(float); s1, g1 = pick(F1); c1 = AUC(y[Cm], b0[Cm] + g1 * F1[Cm])
print(f'reference bua0.3_jbua0.15: select {rs:.6f} confirm {rc:.6f} g {gr} | plain f24: select {s1 - rs:+.7f} confirm {c1 - rc:+.7f}', flush=True)
def report(a, c):
    s_, g = pick(c); cc = AUC(y[Cm], b0[Cm] + g * c[Cm]); fd = [AUC(y[fold == f], b0[fold == f] + g * c[fold == f]) - AUC(y[fold == f], b0[fold == f] + gr * REF[fold == f]) for f in range(4)]
    say(f'ARM {a:12s} standalone {AUC(y, c):.5f} | vs ref: select {s_ - rs:+.7f} confirm {cc - rc:+.7f} | g {g} | folds(e-5) {np.round(np.array(fd) * 1e5).astype(int)} | corr(ref) {np.corrcoef(c, REF)[0, 1]:.4f}')
    np.save(f'work_c5/fable6_{a}_va.npy', c.astype(np.float32))

ARMS = os.environ.get('ARMS', 'ref,predonly,postonly,unorm').split(',')
for a in ARMS:
    if a == 'ref':
        c, Us, Wl = column(U0, V0, Bu, Bu); print('  max |ref - reproduced|:', np.abs(c - REF).max().round(5)); report(a, c)
    elif a == 'predonly': c, _, _ = column(U0, V0, B14, Bu); report(a, c)
    elif a == 'postonly': c, _, _ = column(U0, V0, Bu, B14); report(a, c)
    elif a.startswith('itemb'):   # item intercepts inside the MNL: 'itemb<lam>' posterior + predictive, 'itembp<lam>' posterior only
        post_only = a.startswith('itembp'); lam = float(a[6 if post_only else 5:] or 1); IB = fit_itemb(U0, V0, lam); IBP = not post_only
        c, _, _ = column(U0, V0, Bu, Bu); report(a, c); IB = None
    elif a.startswith('epsp'):   # contamination in the posterior only (predictive plain)
        rng, mu_np, mu, kap, Sw = prep(U0, V0); Vn = V0 / V0.norm(dim=1, keepdim=True).clamp(min=1e-9)
        Us, Wl = posterior(rng, mu_np, mu, kap, Sw, Vn, Bu, eps=float(a[4:])); c = std(np.log(predictive(Us, Wl, Vn, Bu) + 1e-12)); report(a, c)
    elif a.startswith('eps'): c, _, _ = column(U0, V0, Bu, Bu, eps=float(a[3:])); report(a, c)
    elif a.startswith('zia'): c, _, _ = column(U0, V0, Bu, Bu, zia=float(a[3:])); report(a, c)
    elif a.startswith('bcons'):   # Bpred (and Bpost if 'p' suffix) *= exp(aa * z_consistency)
        aa = float(a[5:].rstrip('p')); zc_ = torch.from_numpy(consistency(U0, V0)); Bc = Bu * torch.exp(aa * zc_)
        c, _, _ = column(U0, V0, Bc if a.endswith('p') else Bu, Bc); report(a, c)
    elif a.startswith('bres'):    # Bpred *= exp(aa * z(log posterior resultant length)) from the reference posterior
        aa = float(a[4:]); _, Us, Wl = column(U0, V0, Bu, Bu); rl = np.linalg.norm(np.einsum('nk,nkd->nd', Wl, Us), axis=1)
        zr = np.log(np.clip(rl, 1e-3, 1)); zr = (zr - zr.mean()) / zr.std(); print(f'  resultant z: corr with z_nobs {np.corrcoef(zr, _zj)[0, 1]:.3f}')
        Br = Bu * torch.from_numpy(np.exp(aa * zr).astype(np.float32)); c, _, _ = column(U0, V0, Bu, Br); report(a, c)
    elif a == 'unorm':
        nu = U0.norm(dim=1).clamp(min=1e-6, max=1.0); Bn = Bu * nu; c, _, _ = column(U0, V0, Bn, Bn); report(a, c)
    elif a.startswith('vem'):
        n = int(a[3:]); U, V = U0.clone(), V0.clone(); keep = int(os.environ.get('VKEEP', 0))
        for it in range(n):
            rng, mu_np, mu, kap, Sw = prep(U, V); Vn = V / V.norm(dim=1, keepdim=True).clamp(min=1e-9)
            Us, Wl = posterior(rng, mu_np, mu, kap, Sw, Vn, Bu)
            ubar = torch.from_numpy(np.einsum('nk,nkd->nd', Wl, Us)); rl = ubar.norm(dim=1)
            say(f'  vem sweep {it}: posterior resultant length quantiles 10/50/90 %: {np.round(np.percentile(rl.numpy(), [10, 50, 90]), 3)}')
            V = step(ubar, V, 'v'); say(f'  vem sweep {it}: V step done, mean |V - V0| {(V / V.norm(dim=1, keepdim=True).clamp(min=1e-9) - V0).norm(dim=1).mean():.4f}, share |V|<0.999 {(V.norm(dim=1) < 0.999).float().mean():.3f}')
            U = step(U, V / V.norm(dim=1, keepdim=True).clamp(min=1e-9), 'u'); say(f'  vem sweep {it}: U step done')
        c, _, _ = column(U, V, Bu, Bu, keepV=bool(keep)); report(a + ('k' if keep else ''), c)
say('done')
