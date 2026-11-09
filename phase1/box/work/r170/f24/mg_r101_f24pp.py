# R101 F24++ (magpie): variants of Nihal's F24 (user vMF posterior-predictive under the joint-MAP b14 MNL with outside option),
# self-contained (re-implements docs/LOOP_feinmaster/diag/fm_b2_joint.py + fm_d7_bayes.py on loop-feinmaster, read-only).
# Leak-free as F24: U, V fitted on events < C4 + warm-up clicks h_ts < T0; posteriors use only those; val rows only scored.
# Columns (pool val row order, std-ed, uncentred = F24 form): written to OUTD/r101_<arm>_va.npy
#   f24      : reproduction (uniform prior, c 3.5, kappa scale KS, K samples)
#   cold<k0> : (a) population / exposure-profile prior on u: + k0 * m_u . u, m_u = unit mean V over the user's pre-C4
#              impressions (+ its own val slates: allowed, label-free)
#   shr<k>   : (a2) n-shrunk offset: f24 * n_u / (n_u + k) (n_u = pre-C4 events + warm-up clicks)
#   cu<s>    : (b) per-user outside constant integrated: c_u ~ N(c_hat_u, s^2) per sample, c_hat_u = 3.5 + shrunk logit
#              offset of the user's no-click rate (pre-C4), predictive over (u, c_u) jointly
#   b<B>     : (c) the plug-in vs predictive at other beta (BETA env; joint MAP refit at that beta)
# Screen (laptop): offset gate over BASE (combo val in pool order) + 0.07 * f24, g cross-fitted on 4 event folds.
import os, sys, time, numpy as np, torch
from sklearn.metrics import roc_auc_score as AUC
from scipy.stats import norm, rankdata
t0 = time.time()
def say(*a): print(f'[{time.time() - t0:5.0f}s]', *a, flush=True)
torch.set_num_threads(int(os.environ.get('NT', 8)))
T0, DAY = 1737331200, 86400; C4 = T0 + int(os.environ.get('CUTDAY', 4)) * DAY; NU, NI = 54456, 50000   # CUTDAY: R152 fresh-split support (cut = T0 + CUTDAY days)
B = float(os.environ.get('BETA', 14)); C = 3.5; K = int(os.environ.get('K', 96)); KS = float(os.environ.get('KS', 0.7))
OUTD = os.environ.get('OUTD', 'work_c5/r101'); os.makedirs(OUTD, exist_ok=True)
T = np.load(f"{os.environ.get('DATA_DIR', 'data')}/train.npz"); T = {k: T[k] for k in T.files}
o = np.argsort(T['r_ev'], kind='stable'); cand = T['r_item'][o].reshape(-1, 10); yev = T['r_click'][o].reshape(-1, 10)
pe = np.flatnonzero(T['e_ts'] < C4)
eu_np = T['e_user'][pe].astype(np.int64); so = np.argsort(eu_np, kind='stable'); pe = pe[so]; eu_np = eu_np[so]
eu = torch.from_numpy(eu_np); Ce = torch.from_numpy(cand[pe].astype(np.int64)); Ye = torch.from_numpy(yev[pe].astype(np.float32)); Cf = Ce.reshape(-1)
hu = np.repeat(T['e_user'].astype(np.int64), np.diff(T['h_off'])); m = T['h_ts'] < T0
k = np.unique((hu[m] * NI + T['h_item'][m]) * (1 << 22) + (T['h_ts'][m] - T0 + 30 * DAY) // 60)
wu = torch.from_numpy(k // (NI * (1 << 22))); wi = torch.from_numpy((k // (1 << 22)) % NI)
nev = torch.bincount(eu, minlength=NU).float(); nimp = torch.bincount(Cf, minlength=NI).float(); nwarm = torch.bincount(wu, minlength=NU).float()
say(f'events < C4 {len(pe):,}, warm-up clicks {len(k):,}, beta {B}')

# ---------------- joint MAP (fm_b2_joint.py algorithm), cached
JLW = float(os.environ.get('JLWARM', 1)); LWARM_J = JLW   # R123: warm-up likelihood weight inside the joint MAP fit
JBUA = float(os.environ.get('JBUA', 0))   # R151: per-user beta inside the joint MAP fit (same evidence z as BUA)
_zj = np.log1p((nev + nwarm).numpy()); _zj = (_zj - _zj.mean()) / _zj.std(); _zj = np.minimum(_zj, float(os.environ['BUCL'])) if os.environ.get('BUCL') else _zj; Bj = torch.from_numpy((B * np.exp(JBUA * _zj)).astype(np.float32))
cache = f'{OUTD}/joint_b{B:g}' + (f'_jlw{JLW:g}' if JLW != 1 else '') + (f'_jbua{JBUA:g}' if JBUA else '') + (f"_cl{os.environ['BUCL']}" if os.environ.get('BUCL') and JBUA else '') + (f'_cut{C4}' if C4 != T0 + 4 * DAY else '') + '.npz'   # cut in the name (mia 04:06)
if os.path.exists(cache):
    z_ = np.load(cache); U = torch.from_numpy(z_['U']); V = torch.from_numpy(z_['V'])
else:
    V = torch.from_numpy(np.load(os.environ.get('VSTART', f"{os.environ.get('DATA_DIR', 'data')}/sphfit_c{C4}_k24_lw.npy")).astype(np.float32))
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
                g = Bj[:, None] * (torch.zeros(NU, 8).index_add_(0, eu, (r[:, :, None] * Vc[Ce]).sum(1)) + LWARM_J * torch.zeros(NU, 8).index_add_(0, wu, Vc[wi])); Xn = Yb + g / Lu[:, None]
            else:
                g = torch.zeros(NI, 8).index_add_(0, Cf, (r[:, :, None] * (Bj[eu][:, None] * Uc[eu])[:, None, :]).reshape(-1, 8)) + LWARM_J * torch.zeros(NI, 8).index_add_(0, wi, Bj[wu][:, None] * Uc[wu]); Xn = Yb + g / Li[:, None]
            Xn = Xn / torch.clamp(Xn.norm(dim=1, keepdim=True), min=1.0); Xp, X = X, Xn
        return X
    S0 = LWARM_J * torch.zeros(NU, 8).index_add_(0, wu, V[wi]) + torch.zeros(NU, 8).index_add_(0, eu, (Ye[:, :, None] * V[Ce]).sum(1))
    U = S0 / (S0.norm(dim=1, keepdim=True) + 1e-9)
    for it in range(int(os.environ.get('OUTER', 4))):
        U = step(U, V, 'u'); V = step(U, V, 'v'); say(f'joint outer {it} done')
    np.savez(cache, U=U.numpy(), V=V.numpy())
V = V / V.norm(dim=1, keepdim=True).clamp(min=1e-9)
BIA = float(os.environ.get('BIA', 0))   # R149: per-item taste sharpness exp(BIA * z(log1p impressions < cut)) on V (IS + predictive only)
if BIA:
    _zi = np.log1p(nimp.numpy()); _zi = (_zi - _zi.mean()) / _zi.std(); V = V * torch.from_numpy(np.exp(BIA * _zi).astype(np.float32))[:, None]
Un = U.numpy() / (np.linalg.norm(U.numpy(), axis=1, keepdims=True) + 1e-9); nod = np.linalg.norm(U.numpy(), axis=1) < 1e-6
rng = np.random.default_rng(int(os.environ.get('SEED', 0)))
mu_np = Un.copy(); mu_np[nod] = rng.standard_normal((nod.sum(), 8)); mu_np /= np.linalg.norm(mu_np, axis=1, keepdims=True); mu = torch.from_numpy(mu_np.astype(np.float32))
Sw = torch.zeros(NU, 8).index_add_(0, wu, V[wi])
# Laplace kappa (fm_d7_bayes)
z = B * torch.einsum('ed,ekd->ek', mu[eu], V[Ce]); lse = torch.logsumexp(torch.cat([z, torch.full((len(z), 1), C)], 1), 1); p = torch.exp(z - lse[:, None]); Vc = V[Ce]
g = B * torch.zeros(NU, 8).index_add_(0, eu, ((Ye - p)[:, :, None] * Vc).sum(1)) + B * Sw; mvec = (p[:, :, None] * Vc).sum(1)
trH = B ** 2 * torch.zeros(NU).index_add_(0, eu, (p * (Vc ** 2).sum(2)).sum(1) - (mvec ** 2).sum(1))
kap = np.clip(((g * mu).sum(1) + trH / 8).numpy(), 0.5, None) * KS; del z, lse, p, Vc, mvec
ITEMPP = int(os.environ.get('ITEMPP', 0)); SV = int(os.environ.get('SV', 10))
if ITEMPP:   # R109: kappa_i = tangent Fisher trace / 7 at V_MAP: beta^2 sum over showings of p(1-p)(1-(u.v)^2)
    _z = B * torch.einsum('ed,ekd->ek', mu[eu], V[Ce]); _l = torch.logsumexp(torch.cat([_z, torch.full((len(_z), 1), C)], 1), 1); _p = torch.exp(_z - _l[:, None])
    _uv = torch.einsum('ed,ekd->ek', mu[eu], V[Ce]); _w = (B ** 2) * _p * (1 - _p) * (1 - _uv ** 2) / 7
    kap_i = np.clip(torch.zeros(NI).index_add_(0, Cf, _w.reshape(-1)).numpy(), 5, 5000); del _z, _l, _p, _uv, _w
    print('R109 kappa_i quantiles 1/10/50/90/99 %:', np.round(np.percentile(kap_i, [1, 10, 50, 90, 99]), 1),
          f'share < 20: {(kap_i < 20).mean():.3f}', flush=True)
# exposure-profile prior direction m_u (impressions < C4 + own val slates; label-free)
y_va = None
if os.environ.get('ROWS'):   # R152: any slate-contiguous train row set (10 rows per event, events at/after the cut)
    ri = np.load(os.environ['ROWS']).astype(np.int64); y = T['r_click'][ri].astype(int); N = len(y)
    assert N % 10 == 0 and (T['r_ev'][ri].reshape(-1, 10) == T['r_ev'][ri][::10][:, None]).all() and (T['e_ts'][T['r_ev'][ri]] >= C4).all()
else:
    PZ = np.load(os.environ.get('POOL', 'C:/Users/luka/magpie_pool/pool_r6_rg.npz')); ri = PZ['va_rowidx']; y = PZ['y_va'].astype(int); N = len(y)
tu = T['r_user'][ri].astype(np.int64); ti = T['r_item'][ri].astype(np.int64); eu_v = tu[::10]
Mx = torch.zeros(NU, 8).index_add_(0, torch.from_numpy(np.repeat(eu_np, 10)), V[Cf]).index_add_(0, torch.from_numpy(tu), V[torch.from_numpy(ti)])
m_u = (Mx / Mx.norm(dim=1, keepdim=True).clamp(min=1e-9)).numpy()
nobs = (nev + nwarm).numpy()
_n = nev.numpy(); _k = torch.zeros(NU).index_add_(0, eu, (Ye.sum(1) == 0).float()).numpy(); r0 = _k.sum() / _n.sum()
rt = (_k + 5 * r0) / (_n + 5); c_hat = C + (np.log(rt / (1 - rt)) - np.log(r0 / (1 - r0)))
# R101 (b) per-user c_u uncertainty: Fisher I_u = sum over pre-C4 events of p_e (1 - p_e), p_e = event has-click prob at the MAP
_z = B * torch.einsum('ed,ekd->ek', torch.from_numpy(mu_np.astype(np.float32))[eu], V[Ce]); _pa = 1 - torch.sigmoid(C - torch.logsumexp(_z, 1))
I_u = torch.zeros(NU).index_add_(0, eu, _pa * (1 - _pa)).numpy(); del _z, _pa
cu_sd_u = 1.0 / np.sqrt(I_u + 1.0 / 0.6 ** 2)        # prior sd 0.6 (= the between-user no-click spread) when a user has no events
eoff = np.searchsorted(eu_np, np.arange(NU + 1))
BUA = float(os.environ.get('BUA', 0))   # R146: per-user beta_u = B * exp(BUA * z(log1p nobs)) in the IS posterior + predictive
BUZ = os.environ.get('BUZ', 'all'); _ze = np.log1p({'all': nobs, 'ev': nev.numpy(), 'warm': nwarm.numpy(), 'clk': (torch.zeros(NU).index_add_(0, eu, Ye.sum(1)) + nwarm).numpy()}[BUZ]); _ze = (_ze - _ze.mean()) / _ze.std(); BUCL = os.environ.get('BUCL'); _ze = np.minimum(_ze, float(BUCL)) if BUCL else _ze; Bu = torch.from_numpy((B * np.exp(BUA * _ze)).astype(np.float32))
CUA = float(os.environ.get('CUA', 0)); AGET = float(os.environ.get('AGET', 0)); AGEW = np.exp((C4 - T['e_ts'][pe]) / 3600. / AGET) if AGET else None; AGEW = (AGEW / AGEW.mean()).astype(np.float32) if AGET else None; BUAP = os.environ.get('BUAP'); Bp = torch.from_numpy((B * np.exp(float(BUAP) * _ze)).astype(np.float32)) if BUAP else Bu; BUS = float(os.environ.get('BUS', 0))   # R148: per-sample beta multiplier exp(BUS * N(0,1)) per (user, IS draw): beta_u learned by the posterior
CP = float(os.environ.get('CPOST', C))                 # (c) outside constant used in the posterior + predictive (V, U fixed)
LWARM = float(os.environ.get('LWARM', 1)); K0D = float(os.environ.get('K0D', 0)); TAUP = float(os.environ.get('TAUP', 48))
WANY = float(os.environ.get('WANY', 1)); TAU = float(os.environ.get('TAU', 0))                 # (d) delay tempering: ll x exp(-delay_u / TAU h) (power posterior)
_last = np.full(NU, -1, np.int64); np.maximum.at(_last, eu_np, T['e_ts'][pe])
_vts = np.zeros(NU, np.int64); _vts[eu_v] = T['e_ts'][T['r_ev'][ri][::10]]
delay_h = np.where(_last >= 0, (_vts - _last) / 3600.0, 1e3); temp_u = np.exp(-delay_h / TAU) if TAU > 0 else np.ones(NU)

def vmf(mu_b, kap_b, n):
    d = 8; mm = len(kap_b); kk = np.repeat(kap_b, n); bq = (-2 * kk + np.sqrt(4 * kk ** 2 + (d - 1) ** 2)) / (d - 1)
    x0 = (1 - bq) / (1 + bq); c0 = kk * x0 + (d - 1) * np.log(1 - x0 ** 2); w = np.empty(len(kk)); todo = np.arange(len(kk))
    while len(todo):
        zb = rng.beta((d - 1) / 2, (d - 1) / 2, len(todo)); ww = (1 - (1 + bq[todo]) * zb) / (1 - (1 - bq[todo]) * zb)
        acc = kk[todo] * ww + (d - 1) * np.log(1 - x0[todo] * ww) - c0[todo] >= np.log(rng.random(len(todo))); w[todo[acc]] = ww[acc]; todo = todo[~acc]
    M = np.repeat(mu_b, n, 0); v = rng.standard_normal((len(kk), d)); v -= (v * M).sum(1, keepdims=True) * M; v /= np.linalg.norm(v, axis=1, keepdims=True)
    return (w[:, None] * M + np.sqrt(np.clip(1 - w ** 2, 0, None))[:, None] * v).reshape(mm, n, d).astype(np.float32)

def predictive(prior_k0=0.0, cu_sd=0.0):
    """IS posterior over u (and c_u if cu_sd > 0) per user; returns predictive p for the val rows (pool order)."""
    Us = np.zeros((NU, K, 8), np.float32); Wl = np.zeros((NU, K), np.float32); Cs = np.zeros((NU, K), np.float32); Ms = np.ones((NU, K), np.float32)
    for a in range(0, NU, 3000):
        b_ = min(NU, a + 3000); S = torch.from_numpy(vmf(mu_np[a:b_], kap[a:b_], K))
        sd_ = cu_sd_u[a:b_, None] if (isinstance(cu_sd, str) and cu_sd == 'I') else cu_sd
        cs = torch.from_numpy((np.repeat(c_hat[a:b_, None], K, 1) + sd_ * rng.standard_normal((b_ - a, K))).astype(np.float32)) if (isinstance(cu_sd, str) or cu_sd > 0) else (torch.full((b_ - a, K), CP) + torch.from_numpy((CUA * _ze[a:b_]).astype(np.float32))[:, None])
        e0, e1 = eoff[a], eoff[b_]; lu = torch.from_numpy(eu_np[e0:e1] - a)
        Mk = torch.from_numpy(np.exp(BUS * rng.standard_normal((b_ - a, K))).astype(np.float32)) if BUS > 0 else torch.ones(b_ - a, K)
        zz = (Bu[a:b_][lu][:, None] * Mk[lu])[:, :, None] * torch.einsum('ekd,eid->eki', S[lu], V[Ce[e0:e1]])
        l = torch.logsumexp(torch.cat([zz, cs[lu][:, :, None]], 2), 2)
        lle = (Ye[e0:e1][:, None, :] * zz).sum(2) + (Ye[e0:e1].sum(1) == 0).float()[:, None] * cs[lu] - l
        if AGET:   # R155: per-event age weight exp((C4 - t_e) / AGET h) (AGET > 0: older events count more), mean 1 over all pre-cut events
            lle = lle * torch.from_numpy(AGEW[e0:e1])[:, None]
        if WANY != 1:   # R138: weight the has-click part log P(any|u) / log P(none|u); which-item part kept at 1
            hz = (Ye[e0:e1].sum(1) > 0).float()[:, None]; li = torch.logsumexp(zz, 2)
            lle = hz * ((Ye[e0:e1][:, None, :] * zz).sum(2) - li) + WANY * (hz * (li - l) + (1 - hz) * (cs[lu] - l))
        ll = torch.zeros(b_ - a, K).index_add_(0, lu, lle) + LWARM * Bu[a:b_][:, None] * Mk * torch.einsum('nkd,nd->nk', S, Sw[a:b_])   # (2) warm-up weight
        if TAU > 0: ll = ll * torch.from_numpy(temp_u[a:b_].astype(np.float32))[:, None]
        if K0D > 0:   # (1) drift prior: + kappa0 * exp(-delay/TAUP) * u . u_MAP (log vMF, keeps the direction as the data fades)
            ll = ll + torch.from_numpy((K0D * np.exp(-delay_h[a:b_] / TAUP)).astype(np.float32))[:, None] * torch.einsum('nkd,nd->nk', S, mu[a:b_])
        if prior_k0 > 0: ll = ll + prior_k0 * torch.einsum('nkd,nd->nk', S, torch.from_numpy(m_u[a:b_].astype(np.float32)))
        lq = torch.from_numpy(kap[a:b_].astype(np.float32))[:, None] * torch.einsum('nkd,nd->nk', S, mu[a:b_])
        lw = ll - lq; lw = lw - lw.max(1, keepdim=True).values; w = torch.exp(lw); w = w / w.sum(1, keepdim=True)
        Us[a:b_] = S.numpy(); Wl[a:b_] = w.numpy(); Cs[a:b_] = cs.numpy(); Ms[a:b_] = Mk.numpy()
    Vv = V[torch.from_numpy(ti.reshape(-1, 10))]; pred = np.zeros((len(eu_v), 10))
    if ITEMPP:
        _items = np.unique(ti); VS = np.zeros((NI, SV, 8), np.float32); VS[_items] = vmf(V.numpy()[_items].astype(np.float64), kap_i[_items], SV)
        VS_t = torch.from_numpy(VS); kidx = torch.arange(K) % SV
    global EV_STATS; EV_STATS = dict(pbar=np.zeros(len(eu_v)), var=np.zeros(len(eu_v)), plug=np.zeros(len(eu_v)))
    for a in range(0, len(eu_v), 4000):
        b_ = min(len(eu_v), a + 4000); uu = eu_v[a:b_]; S = torch.from_numpy(Us[uu]); w = torch.from_numpy(Wl[uu]); cs = torch.from_numpy(Cs[uu])
        if ITEMPP:
            Vk = VS_t[torch.from_numpy(ti.reshape(-1, 10)[a:b_])][:, :, kidx, :]          # (n, 10 items, K, 8)
            zz = B * torch.einsum('nkd,nikd->nki', S, Vk)
        else:
            zz = (Bp[torch.from_numpy(uu)][:, None] * torch.from_numpy(Ms[uu]))[:, :, None] * torch.einsum('nkd,nid->nki', S, Vv[a:b_])
        l = torch.logsumexp(torch.cat([zz, cs[:, :, None]], 2), 2)
        pred[a:b_] = (w[:, :, None] * torch.exp(zz - l[:, :, None])).sum(1).numpy()
        # R106: per-event posterior stats of P(any click) = sum over the slate of p (outside option in the softmax)
        pany = torch.exp(zz - l[:, :, None]).sum(2); pb = (w * pany).sum(1)
        EV_STATS['pbar'][a:b_] = pb.numpy(); EV_STATS['var'][a:b_] = (w * (pany - pb[:, None]) ** 2).sum(1).numpy()
        ub = (w[:, :, None] * S).sum(1); ub = ub / ub.norm(dim=1, keepdim=True).clamp(min=1e-9)
        z1 = B * torch.einsum('nd,nid->ni', ub, Vv[a:b_]); l1 = torch.logsumexp(torch.cat([z1, cs.mean(1, keepdim=True)], 1), 1)
        EV_STATS['plug'][a:b_] = torch.exp(z1 - l1[:, None]).sum(1).numpy()
    return pred.ravel()

std = lambda v: (v - v.mean()) / (v.std() + 1e-12)
ARMS = os.environ.get('ARMS', 'f24,cold2,cold5,shr5,shr20,cu0.3,cu0.6').split(',')
cols = {}
for a in ARMS:
    if a == 'f24':
        _pr = predictive(); cols[a] = std(np.log(_pr + 1e-12))
        np.savez(f'{OUTD}/r106_evstats' + (f'_c{CP:g}' if CP != C else '') + (f'_tau{TAU:g}' if TAU else '') + (f'_wany{WANY:g}' if WANY != 1 else '') + (f'_bua{BUA:g}' if BUA else '') + (f'_bus{BUS:g}' if BUS else '') + (f'_bia{BIA:g}' if BIA else '') + (f'_cua{CUA:g}' if CUA else '') + (f'_jbua{JBUA:g}' if JBUA else '') + (f'_aget{AGET:g}' if AGET else '') + (f'_buap{BUAP}' if BUAP else '') + (f'_cl{BUCL}' if BUCL else '') + (f'_{BUZ}' if BUZ != 'all' else '') + os.environ.get('TAG', '') + '.npz', **EV_STATS)
        np.save(f'{OUTD}/r101_raw_' + (f'c{CP:g}' if CP != C else 'c3.5') + (f'_tau{TAU:g}' if TAU else '') + (f'_k0d{K0D:g}_taup{TAUP:g}' if K0D else '') + (f'_lw{LWARM:g}' if LWARM != 1 else '') + (f'_jlw{JLW:g}' if JLW != 1 else '') + (f'_wany{WANY:g}' if WANY != 1 else '') + (f'_bua{BUA:g}' if BUA else '') + (f'_bus{BUS:g}' if BUS else '') + (f'_bia{BIA:g}' if BIA else '') + (f'_cua{CUA:g}' if CUA else '') + (f'_jbua{JBUA:g}' if JBUA else '') + (f'_aget{AGET:g}' if AGET else '') + (f'_buap{BUAP}' if BUAP else '') + (f'_cl{BUCL}' if BUCL else '') + (f'_{BUZ}' if BUZ != 'all' else '') + os.environ.get('TAG', '') + '_p.npy', _pr.astype(np.float32))
    elif a.startswith('cold'): cols[a] = std(np.log(predictive(prior_k0=float(a[4:])) + 1e-12))
    elif a == 'cuI': cols[a] = std(np.log(predictive(cu_sd='I') + 1e-12))
    elif a.startswith('cu'): cols[a] = std(np.log(predictive(cu_sd=float(a[2:])) + 1e-12))
    elif a.startswith('shr'):
        f = cols.get('f24'); f = f if f is not None else std(np.log(predictive() + 1e-12)); kk = float(a[3:]); n_ = np.repeat(nobs[eu_v], 10)
        cols[a] = std(f * n_ / (n_ + kk))
    np.save(f'{OUTD}/r101_{a}_b{B:g}' + (f'_c{CP:g}' if CP != C else '') + (f'_tau{TAU:g}' if TAU else '') + (f'_k0d{K0D:g}_taup{TAUP:g}' if K0D else '') + (f'_lw{LWARM:g}' if LWARM != 1 else '') + ('_itempp' if ITEMPP else '') + (f'_jlw{JLW:g}' if JLW != 1 else '') + (f'_wany{WANY:g}' if WANY != 1 else '') + (f'_bua{BUA:g}' if BUA else '') + (f'_bus{BUS:g}' if BUS else '') + (f'_bia{BIA:g}' if BIA else '') + (f'_cua{CUA:g}' if CUA else '') + (f'_jbua{JBUA:g}' if JBUA else '') + (f'_aget{AGET:g}' if AGET else '') + (f'_buap{BUAP}' if BUAP else '') + (f'_cl{BUCL}' if BUCL else '') + (f'_{BUZ}' if BUZ != 'all' else '') + os.environ.get('TAG', '') + '_va.npy', cols[a].astype(np.float32)); say(f'arm {a}: standalone AUC {AUC(y, cols[a]):.5f}')

# ---------------- laptop screen: offset over BASE + 0.07 * f24 (combo14b stand-in when BASE = combo13s/14b is not local)
if os.environ.get('BASE'):
    b0 = np.load(os.environ['BASE']).astype(np.float64).ravel(); assert len(b0) == N
    zb = norm.ppf((rankdata(b0) - 0.5) / N); f24 = cols.get('f24', std(np.log(predictive() + 1e-12)))
    base = zb + 0.07 * f24 if int(os.environ.get('WITH_F24', 1)) else zb
    ev = T['r_ev'][ri]; fold = (ev.astype(np.int64) * 2654435761 % 2**32) % 4
    b_f = np.array([AUC(y[fold == f], base[fold == f]) for f in range(4)])
    print(f"\nscreen base {'BASE + 0.07 f24' if int(os.environ.get('WITH_F24', 1)) else 'BASE'}: AUC {AUC(y, base):.5f}; offset gains (g picked on the other 3 folds from 0.01..0.12)")
    for a, c_ in cols.items():
        if a == 'f24' and int(os.environ.get('WITH_F24', 1)): continue
        x = c_ - (f24 if a != 'f24' and a.startswith(('cold', 'cu')) and int(os.environ.get('RESID', 0)) else 0)
        d = []
        for f in range(4):
            tr = fold != f; best = max((AUC(y[tr], base[tr] + g * x[tr]), g) for g in (-0.06, -0.03, 0.01, 0.02, 0.03, 0.05, 0.07, 0.09, 0.12))[1]
            d.append(AUC(y[fold == f], base[fold == f] + best * x[fold == f]) - b_f[f])
        d = np.array(d); print(f'  {a:10s} {d.mean():+.6f} folds {np.round(d * 1e5).astype(int)} ({(d > 0).sum()}/4)')
say('done')
