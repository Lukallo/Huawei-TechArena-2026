# R101 F24++ EVAL side (magpie): the tau-tempered / CPOST variant of F24 for eval.npz rows, mirroring Nihal's fm_f24_ev.py
# (loop-feinmaster, read-only): joint b14 MAP refit at C7 on ALL train events (< C7) + warm-up keys = train histories h_ts < T0
# plus eval history clicks strictly before their own eval event, keyed (user, item, minute), deduped against train warm-ups
# and labelled train clicks. Posterior per user by vMF IS (same as val); the delay tempering is applied PER EVAL EVENT
# (weights_e ~ exp(temp_e * ll_u) / q, temp_e = exp(-delay_e / TAU), delay_e = eval event ts - user's last train event).
# Writes OUTD/r101_ev_<tag>_lp.npy (raw log mean p) and OUTD/r101_ev_<tag>.npy (std over eval rows), eval.npz row order.
#   TAU=48 CPOST=4.5 OUTD=box/work/r101 python tools/loop/mg_r101_f24pp_ev.py
import os, time, numpy as np, torch
t0 = time.time()
def say(*a): print(f'[{time.time() - t0:5.0f}s]', *a, flush=True)
torch.set_num_threads(int(os.environ.get('NT', 8)))
T0, DAY = 1737331200, 86400; CUT = T0 + 7 * DAY; NU, NI = 54456, 50000
B = float(os.environ.get('BETA', 14)); C = 3.5; CP = float(os.environ.get('CPOST', C)); TAU = float(os.environ.get('TAU', 0))
K = int(os.environ.get('K', 96)); KS = float(os.environ.get('KS', 0.7)); SEED = int(os.environ.get('SEED', 0))
OUTD = os.environ.get('OUTD', 'work_c5/r101'); os.makedirs(OUTD, exist_ok=True); D_ = os.environ.get('DATA_DIR', 'data')
T = np.load(f'{D_}/train.npz'); T = {k: T[k] for k in T.files}; E = np.load(f'{D_}/eval.npz'); E = {k: E[k] for k in E.files}
o = np.argsort(T['r_ev'], kind='stable'); cand = T['r_item'][o].reshape(-1, 10); yev = T['r_click'][o].reshape(-1, 10)
pe = np.flatnonzero(T['e_ts'] < CUT); eu_np = T['e_user'][pe].astype(np.int64); so = np.argsort(eu_np, kind='stable'); pe = pe[so]; eu_np = eu_np[so]
eu = torch.from_numpy(eu_np); Ce = torch.from_numpy(cand[pe].astype(np.int64)); Ye = torch.from_numpy(yev[pe].astype(np.float32)); Cf = Ce.reshape(-1)
eoff = np.searchsorted(eu_np, np.arange(NU + 1))
key = lambda u, i, ts: (u.astype(np.int64) * NI + i) * (1 << 22) + (ts - T0 + 30 * DAY) // 60
hu = np.repeat(T['e_user'].astype(np.int64), np.diff(T['h_off'])); m = T['h_ts'] < T0
k = np.unique(key(hu[m], T['h_item'][m], T['h_ts'][m]))
xu = np.repeat(E['e_user'].astype(np.int64), np.diff(E['h_off'])); xts = np.repeat(E['e_ts'], np.diff(E['h_off'])); mm = E['h_ts'] < xts
ke = np.unique(key(xu[mm], E['h_item'][mm], E['h_ts'][mm]))
c1 = T['r_click'] == 1; kl = np.unique(key(T['r_user'][c1], T['r_item'][c1], T['e_ts'][T['r_ev'][c1]]))
k = np.union1d(k, np.setdiff1d(ke, np.union1d(k, kl)))
wu = torch.from_numpy(k // (NI * (1 << 22))); wi = torch.from_numpy((k // (1 << 22)) % NI)
nev = torch.bincount(eu, minlength=NU).float(); nimp = torch.bincount(Cf, minlength=NI).float()
WANY = float(os.environ.get('WANY', 1)); BUA = float(os.environ.get('BUA', 0))   # R146: beta_u = B * exp(BUA * z(log1p(events + warm-up keys))), z within this side (as val)
BUZ = os.environ.get('BUZ', 'all'); _nw = torch.bincount(wu, minlength=NU).float()
_ze = np.log1p({'all': nev + _nw, 'ev': nev, 'warm': _nw, 'clk': torch.zeros(NU).index_add_(0, eu, Ye.sum(1)) + _nw}[BUZ].numpy()); _ze = (_ze - _ze.mean()) / _ze.std(); _ze = np.minimum(_ze, float(os.environ['BUCL'])) if os.environ.get('BUCL') else _ze; Bu = torch.from_numpy((B * np.exp(BUA * _ze)).astype(np.float32))
say(f'events < C7 {len(pe):,}, warm-up keys {len(k):,}; beta {B} CPOST {CP} TAU {TAU}')
JBUA = float(os.environ.get('JBUA', 0))   # R151: per-user beta inside the joint MAP fit (z of log1p(events + warm-up keys), this side)
_zj = np.log1p((nev + _nw).numpy()); _zj = (_zj - _zj.mean()) / _zj.std(); Bj = torch.from_numpy((B * np.exp(JBUA * _zj)).astype(np.float32))
cache = f'{OUTD}/joint_ev_b{B:g}' + (f'_jbua{JBUA:g}' if JBUA else '') + '.npz'
if os.path.exists(cache):
    z_ = np.load(cache); U = torch.from_numpy(z_['U']); V = torch.from_numpy(z_['V'])
else:   # fm_b2_joint.py algorithm at C7
    V = torch.from_numpy(np.load(f'{D_}/sphfit_c{CUT}_k24_lw.npy').astype(np.float32))
    Lu = Bj ** 2 * (0.5 * nev + 1e-3); Li = B ** 2 * (0.25 * nimp + 1e-3)
    def probs(U, V):
        z = Bj[eu][:, None] * torch.einsum('ed,ekd->ek', U[eu], V[Ce]); lse = torch.logsumexp(torch.cat([z, torch.full((len(z), 1), C)], 1), 1); return torch.exp(z - lse[:, None])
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
    S0 = torch.zeros(NU, 8).index_add_(0, wu, V[wi]) + torch.zeros(NU, 8).index_add_(0, eu, (Ye[:, :, None] * V[Ce]).sum(1)); U = S0 / (S0.norm(dim=1, keepdim=True) + 1e-9)
    for it in range(int(os.environ.get('OUTER', 4))):
        U = step(U, V, 'u'); V = step(U, V, 'v'); say(f'joint outer {it}')
    np.savez(cache, U=U.numpy(), V=V.numpy())
V = V / V.norm(dim=1, keepdim=True).clamp(min=1e-9)
Un = U.numpy() / (np.linalg.norm(U.numpy(), axis=1, keepdims=True) + 1e-9); nod = np.linalg.norm(U.numpy(), axis=1) < 1e-6
rng = np.random.default_rng(SEED); mu_np = Un.copy(); mu_np[nod] = rng.standard_normal((nod.sum(), 8)); mu_np /= np.linalg.norm(mu_np, axis=1, keepdims=True)
mu = torch.from_numpy(mu_np.astype(np.float32)); Sw = torch.zeros(NU, 8).index_add_(0, wu, V[wi])
z = B * torch.einsum('ed,ekd->ek', mu[eu], V[Ce]); lse = torch.logsumexp(torch.cat([z, torch.full((len(z), 1), C)], 1), 1); p = torch.exp(z - lse[:, None]); Vc = V[Ce]
g = B * torch.zeros(NU, 8).index_add_(0, eu, ((Ye - p)[:, :, None] * Vc).sum(1)) + B * Sw; mvec = (p[:, :, None] * Vc).sum(1)
trH = B ** 2 * torch.zeros(NU).index_add_(0, eu, (p * (Vc ** 2).sum(2)).sum(1) - (mvec ** 2).sum(1))
kap = np.clip(((g * mu).sum(1) + trH / 8).numpy(), 0.5, None) * KS; del z, lse, p, Vc, mvec
def vmf(mu_b, kap_b, n):
    d = 8; mm_ = len(kap_b); kk = np.repeat(kap_b, n); bq = (-2 * kk + np.sqrt(4 * kk ** 2 + (d - 1) ** 2)) / (d - 1)
    x0 = (1 - bq) / (1 + bq); c0 = kk * x0 + (d - 1) * np.log(1 - x0 ** 2); w = np.empty(len(kk)); todo = np.arange(len(kk))
    while len(todo):
        zb = rng.beta((d - 1) / 2, (d - 1) / 2, len(todo)); ww = (1 - (1 + bq[todo]) * zb) / (1 - (1 - bq[todo]) * zb)
        acc = kk[todo] * ww + (d - 1) * np.log(1 - x0[todo] * ww) - c0[todo] >= np.log(rng.random(len(todo))); w[todo[acc]] = ww[acc]; todo = todo[~acc]
    M = np.repeat(mu_b, n, 0); v = rng.standard_normal((len(kk), d)); v -= (v * M).sum(1, keepdims=True) * M; v /= np.linalg.norm(v, axis=1, keepdims=True)
    return (w[:, None] * M + np.sqrt(np.clip(1 - w ** 2, 0, None))[:, None] * v).reshape(mm_, n, d).astype(np.float32)
Us = np.zeros((NU, K, 8), np.float32); LL = np.zeros((NU, K), np.float32); LQ = np.zeros((NU, K), np.float32)
for a in range(0, NU, 3000):
    b_ = min(NU, a + 3000); S = torch.from_numpy(vmf(mu_np[a:b_], kap[a:b_], K)); e0, e1 = eoff[a], eoff[b_]; lu = torch.from_numpy(eu_np[e0:e1] - a)
    zz = Bu[a:b_][lu][:, None, None] * torch.einsum('ekd,eid->eki', S[lu], V[Ce[e0:e1]]); l = torch.logsumexp(torch.cat([zz, torch.full(zz.shape[:2] + (1,), CP)], 2), 2)
    lle = (Ye[e0:e1][:, None, :] * zz).sum(2) + (Ye[e0:e1].sum(1) == 0).float()[:, None] * CP - l
    if WANY != 1:   # has-click part weighted WANY (as the val side)
        hz = (Ye[e0:e1].sum(1) > 0).float()[:, None]; li = torch.logsumexp(zz, 2)
        lle = hz * ((Ye[e0:e1][:, None, :] * zz).sum(2) - li) + WANY * (hz * (li - l) + (1 - hz) * (CP - l))
    LL[a:b_] = (torch.zeros(b_ - a, K).index_add_(0, lu, lle) + Bu[a:b_][:, None] * torch.einsum('nkd,nd->nk', S, Sw[a:b_])).numpy()
    LQ[a:b_] = (torch.from_numpy(kap[a:b_].astype(np.float32))[:, None] * torch.einsum('nkd,nd->nk', S, mu[a:b_])).numpy(); Us[a:b_] = S.numpy()
say('IS samples + log-likelihoods done')
oe = np.argsort(E['r_ev'], kind='stable'); assert (E['r_ev'][oe].reshape(-1, 10) == np.arange(len(E['e_ts']))[:, None]).all()
ue = E['e_user'].astype(np.int64); it_e = torch.from_numpy(E['r_item'][oe].reshape(-1, 10).astype(np.int64)); Ev = len(ue)
last = np.full(NU, -1, np.int64); np.maximum.at(last, eu_np, T['e_ts'][pe])
delay = np.where(last[ue] >= 0, (E['e_ts'] - last[ue]) / 3600.0, 1e3); temp = np.exp(-delay / TAU) if TAU > 0 else np.ones(Ev)
pred = np.zeros((Ev, 10))
ev_pbar = np.zeros(Ev); ev_plug = np.zeros(Ev); ev_var = np.zeros(Ev)   # R106 per-eval-event posterior stats of P(any)
for a in range(0, Ev, 4000):
    b_ = min(Ev, a + 4000); uu = ue[a:b_]; S = torch.from_numpy(Us[uu])
    lw = torch.from_numpy(temp[a:b_].astype(np.float32))[:, None] * torch.from_numpy(LL[uu]) - torch.from_numpy(LQ[uu])
    w = torch.softmax(lw, 1); zz = Bu[torch.from_numpy(uu)][:, None, None] * torch.einsum('nkd,nid->nki', S, V[it_e[a:b_]])
    l = torch.logsumexp(torch.cat([zz, torch.full(zz.shape[:2] + (1,), CP)], 2), 2)
    pred[a:b_] = (w[:, :, None] * torch.exp(zz - l[:, :, None])).sum(1).numpy()
    pany = torch.exp(zz - l[:, :, None]).sum(2); pb = (w * pany).sum(1); ev_pbar[a:b_] = pb.numpy(); ev_var[a:b_] = (w * (pany - pb[:, None]) ** 2).sum(1).numpy()
    ub = (w[:, :, None] * S).sum(1); ub = ub / ub.norm(dim=1, keepdim=True).clamp(min=1e-9)
    z1 = B * torch.einsum('nd,nid->ni', ub, V[it_e[a:b_]]); l1 = torch.logsumexp(torch.cat([z1, torch.full((len(z1), 1), CP)], 1), 1)
    ev_plug[a:b_] = torch.exp(z1 - l1[:, None]).sum(1).numpy()
lp = np.empty(len(E['r_ev'])); lp[oe] = np.log(pred.ravel() + 1e-12)          # back to eval.npz row order
np.savez(f"{OUTD}/r106_evstats_ev" + (f'_c{CP:g}' if CP != C else '') + (f'_tau{TAU:g}' if TAU else '') + (f'_wany{WANY:g}' if WANY != 1 else '') + (f'_bua{BUA:g}' if BUA else '') + (f"_cl{os.environ['BUCL']}" if os.environ.get('BUCL') else '') + (f'_jbua{JBUA:g}' if JBUA else '') + (f'_{BUZ}' if BUZ != 'all' else '') + '.npz', pbar=ev_pbar, plug=ev_plug, var=ev_var)   # per eval EVENT (event index)
tag = f'b{B:g}' + (f'_c{CP:g}' if CP != C else '') + (f'_tau{TAU:g}' if TAU else '') + (f'_wany{WANY:g}' if WANY != 1 else '') + (f'_bua{BUA:g}' if BUA else '') + (f"_cl{os.environ['BUCL']}" if os.environ.get('BUCL') else '') + (f'_jbua{JBUA:g}' if JBUA else '') + (f'_{BUZ}' if BUZ != 'all' else '')
np.save(f'{OUTD}/r101_ev_{tag}_lp.npy', lp.astype(np.float32)); np.save(f'{OUTD}/r101_ev_{tag}.npy', ((lp - lp.mean()) / lp.std()).astype(np.float32))
say(f'saved {OUTD}/r101_ev_{tag}.npy (eval.npz row order, {len(lp):,} rows); delay h median {np.median(delay):.1f}, mean temp {temp.mean():.3f}')
