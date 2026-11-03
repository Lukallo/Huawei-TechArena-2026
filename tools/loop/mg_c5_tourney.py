# magpie cycle 5: TASTE-ESTIMATOR TOURNAMENT on the calibrated twin v3 (truth known).
# Each entrant builds item vectors V (NI, k) from twin data with ts < C4 only (same inputs production would have).
# Scores (diagnostic only, truth used for scoring, never for fitting):
#   item cos-to-truth: linear gauge map k->8 fitted on items with >= 31 click cells, applied to all; mean cos by bucket
#   user cos-to-truth: Rocchio user (unit sum of the user's clicked V) through the same map, by user click-count bucket
#   global AUC of the light recipe: run tools/loop/mg_c4_oracle.py with ARMS=V=work_c5/V_<name>.npy (separate step)
# Run from the magpie root: python -P tools/loop/mg_c5_tourney.py   (env ENT=comma list of entrants; SCORE_ONLY=1)
import os, sys, json, time, numpy as np, scipy.sparse as sp
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from mg_c4_twin3_common import T0, DAY, C4, NU, NI, F32, unit, user_sum, first_events

D = 'work_c4/twin3'; O = 'work_c5'; t0 = time.time(); os.makedirs(O, exist_ok=True)
def log(*a): print(f'[{time.time() - t0:5.0f}s]', *a, flush=True)
T = np.load(f'{D}/train.npz'); TR = np.load(f'{D}/truth.npz')
eu = T['e_user'].astype(np.int64); ets = T['e_ts']
C = T['r_item'].reshape(-1, 10).astype(np.int64); Y = T['r_click'].reshape(-1, 10).astype(bool)
hoff = T['h_off']; hitem = T['h_item']; hts = T['h_ts']
pre = np.flatnonzero(ets < C4)
hu = np.repeat(eu, np.diff(hoff)); okh = hts < C4
_hk = np.unique(hu[okh] * NI + hitem[okh].astype(np.int64)); Hu, Hi = _hk // NI, _hk % NI   # slate-less logged clicks < C4 (deduped; h_* repeats per event)
cu_ = np.r_[Hu, np.repeat(eu[pre], 10)[Y[pre].ravel()]]; ci_ = np.r_[Hi, C[pre][Y[pre]]]
key = np.unique(cu_ * NI + ci_); Lu, Li = key // NI, key % NI; del cu_, ci_
sk = ~Y[pre]; skey = np.unique(np.repeat(eu[pre], 10)[sk.ravel()] * NI + C[pre][sk]); skey = skey[~np.isin(skey, key)]
Su, Si = skey // NI, skey % NI
n_item = np.bincount(Li, minlength=NI); n_clk = np.bincount(Lu, minlength=NU)
imp = np.bincount(C[pre].ravel(), minlength=NI).astype(float)
Vt, Ut = TR['V'], TR['U']
log(f'click cells {len(Lu):,}, skip cells {len(Su):,}, pre events {len(pre):,}, slate-less clicks {len(Hu):,}')

# ---------------------------------------------------------------- scoring
IB = [(1, 10), (11, 30), (31, 10**9)]; UB = [(1, 5), (6, 20), (21, 10**9)]
def score(name, V):
    V = np.asarray(V, np.float64); Vu = unit(V)
    g = n_item >= 31
    A = np.linalg.lstsq(Vu[g], Vt[g], rcond=None)[0]; V8 = unit(Vu @ A)
    c = (V8 * Vt).sum(1); r = dict(name=name, k=V.shape[1])
    for lo, hi in IB:
        m = (n_item >= lo) & (n_item <= hi); r[f'i{lo}'] = float(c[m].mean())
    U8 = unit(user_sum(Lu, Li, Vu) @ A); cu = (U8 * Ut).sum(1)
    for lo, hi in UB:
        m = (n_clk >= lo) & (n_clk <= hi); r[f'u{lo}'] = float(cu[m].mean())
    log(f"{name:14s} k{r['k']:2d} item cos 1-10 {r['i1']:.4f} 11-30 {r['i11']:.4f} 31+ {r['i31']:.4f} | "
        f"user cos 1-5 {r['u1']:.4f} 6-20 {r['u6']:.4f} 21+ {r['u21']:.4f}")
    return r

# ---------------------------------------------------------------- entrants
def ent_file(path, key='V'):
    def f():
        z = np.load(path); return z[key] if path.endswith('.npz') else z
    return f

def _solve(Wm, WTm, F, lam, G0=None):
    k = F.shape[1]; G = np.empty((Wm.shape[0], k, k))
    for a in range(k):   # pairwise sparse mat-vecs (no nnz x k^2 temporary)
        Za = Wm @ (F[:, a:a + 1] * F[:, a:])
        G[:, a, a:] = Za; G[:, a:, a] = Za
    b = np.asarray(WTm @ F)
    if G0 is not None: G += G0[None]
    G[:, np.arange(F.shape[1]), np.arange(F.shape[1])] += lam
    return np.linalg.solve(G, b[:, :, None])[:, :, 0]

def ent_sals(K=16, A=0.3, LAM=3.0, WS=0.25, SW=20, seed=0):
    """L1 signed observed-only ALS (clicks +1 weight 1, skips -A weight WS), same form as mg_l1_sals.py."""
    def f():
        U = np.r_[Lu, Su]; I = np.r_[Li, Si]; t = np.r_[np.ones(len(Lu)), -A * np.ones(len(Su))]; w = np.r_[np.ones(len(Lu)), WS * np.ones(len(Su))]
        Wu = sp.csr_matrix((w, (U, I)), shape=(NU, NI)); WTu = sp.csr_matrix((w * t, (U, I)), shape=(NU, NI)); Wi, WTi = Wu.T.tocsr(), WTu.T.tocsr()
        Q = np.random.default_rng(seed).normal(0, 0.1, (NI, K))
        for s in range(SW):
            P = _solve(Wu, WTu, Q, LAM); Q = _solve(Wi, WTi, P, LAM)
        return Q
    return f

def ent_wals(K=16, alpha=10.0, LAM=1.0, w0=0.02, SW=12, seed=0):
    """Implicit WALS (Hu-Koren): click cells confidence 1+alpha, every other cell target 0 with weight w0 (gram trick)."""
    def f():
        w = np.full(len(Lu), alpha)
        Cu = sp.csr_matrix((w, (Lu, Li)), shape=(NU, NI)); Bu = sp.csr_matrix((1 + w, (Lu, Li)), shape=(NU, NI))
        Ci, Bi = Cu.T.tocsr(), Bu.T.tocsr()
        Q = np.random.default_rng(seed).normal(0, 0.1, (NI, K))
        for s in range(SW):
            P = _solve(Cu, Bu, Q, LAM, w0 * Q.T @ Q); Q = _solve(Ci, Bi, P, LAM, w0 * P.T @ P)
        return Q
    return f

def ent_mnl(init='ftprod', k=14, epochs=10, lr=0.01, warm_w=0.5, seed=0):
    """Joint 11-way MNL of item AND user vectors on the unit sphere over all slates < C4 (clicked and no-click events,
    skips as alternatives, outside option with a per-user bias c_u), + slate-less clicks as pseudo-slates (clicked vs 9
    impression-rate companions, no outside option, weight warm_w). Utility beta*u.v + b_i + gamma*rep. Init: V from the
    `init` entrant, U = Rocchio of it. Adam; unit renorm after each step; early stop on 10% held events."""
    def f():
        import torch
        torch.manual_seed(seed); rng = np.random.default_rng(seed)
        V0 = unit(np.asarray(ENT[init](), np.float64)); kk = V0.shape[1]
        U0 = unit(user_sum(Lu, Li, V0)); U0[n_clk == 0] = unit(rng.normal(size=((n_clk == 0).sum(), kk)))
        rate = (np.bincount(eu[pre], weights=Y[pre].any(1), minlength=NU) + 3 * 0.63) / (np.bincount(eu[pre], minlength=NU) + 3)
        V = torch.tensor(V0, dtype=torch.float32, requires_grad=True); U = torch.tensor(U0, dtype=torch.float32, requires_grad=True)
        bi = torch.zeros(NI, requires_grad=True); cu = torch.tensor(np.log((1 - rate) / rate) + 0.0, dtype=torch.float32, requires_grad=True)
        beta = torch.tensor(5.0, requires_grad=True); cg = torch.tensor(0.0, requires_grad=True)
        opt = torch.optim.Adam([{'params': [V, U], 'lr': lr}, {'params': [bi, cu, beta, cg], 'lr': lr * 3}])
        Rep = np.load(f'{D}/twin.npz')['rep'][pre].astype(np.float32)
        perm = rng.permutation(len(pre)); nh = len(pre) // 10; hold, trn = perm[:nh], perm[nh:]
        comp = rng.choice(NI, size=(len(Hu), 9), p=imp / imp.sum())
        Ce = torch.tensor(C[pre]); Ye = torch.tensor(Y[pre]); Ue = torch.tensor(eu[pre]); Re = torch.tensor(Rep)
        Cw = torch.tensor(np.c_[Hi, comp]); Uw = torch.tensor(Hu)
        def ev_loss(ix):
            ix = torch.tensor(ix); c, y, u = Ce[ix], Ye[ix], Ue[ix]
            z = beta * torch.einsum('nd,nkd->nk', U[u], V[c]) + bi[c]
            z0 = cu[u] + cg; zz = torch.cat([z, z0[:, None]], 1)
            yy = torch.cat([y.float(), (~y.any(1)).float()[:, None]], 1)
            return -(torch.log_softmax(zz, 1) * yy).sum() / len(ix)
        def warm_loss(ix):
            ix = torch.tensor(ix); c, u = Cw[ix], Uw[ix]
            z = beta * torch.einsum('nd,nkd->nk', U[u], V[c]) + bi[c]
            return -torch.log_softmax(z, 1)[:, 0].mean()
        B = 4096; nb = len(trn) // B; wb = max(1, len(Hu) // nb)
        best = (1e9, V0, U0)
        for ep in range(epochs):
            o = rng.permutation(trn); ow = rng.permutation(len(Hu))
            for j in range(nb):
                opt.zero_grad(); L = ev_loss(o[j * B:(j + 1) * B]) + warm_w * warm_loss(ow[j * wb:(j + 1) * wb]); L.backward(); opt.step()
                with torch.no_grad():
                    V.div_(V.norm(dim=1, keepdim=True).clamp_min(1e-9)); U.div_(U.norm(dim=1, keepdim=True).clamp_min(1e-9))
            with torch.no_grad():
                hl = float(sum(ev_loss(hold[i:i + 20000]) * len(hold[i:i + 20000]) for i in range(0, nh, 20000)) / nh)
            log(f'  mnl ep {ep + 1}: held loss {hl:.5f} beta {float(beta):.3f}')
            if hl < best[0]: best = (hl, V.detach().numpy().copy(), U.detach().numpy().copy())
        np.save(f'{O}/U_mnl_{init}.npy', best[2]); return best[1]
    return f

def ent_avg(members, ref):
    """Truth-free alignment: map each member onto the reference entrant's space by least squares on items with >= 10
    click cells, unit-normalise, average, unit-normalise."""
    def f():
        R = unit(np.asarray(ENT[ref](), np.float64)); g = n_item >= 10; acc = np.zeros_like(R)
        for m in members:
            X = unit(np.asarray(ENT[m](), np.float64)); A = np.linalg.lstsq(X[g], R[g], rcond=None)[0]; acc += unit(X @ A)
        return acc / len(members)
    return f

_cache = {}
def cached(name, fn):
    def f():
        if name not in _cache:
            p = f'{O}/V_{name}.npy'
            if os.path.exists(p): _cache[name] = np.load(p)
            else:
                t = time.time(); _cache[name] = np.asarray(fn(), F32); np.save(p, _cache[name]); log(f'built {name} in {time.time() - t:.0f}s')
        return _cache[name]
    return f

ENT = {}
ENT['ft8'] = cached('ft8', ent_file(f'{D}/ft_c{C4}_k14_r0.4_c0.35_e8.npz'))
ENT['ftprod'] = cached('ftprod', ent_file(f'{D}/ft_c{C4}_k14_r0.4_c0.35_e16_lw0.3.npz'))
_sph = [f for f in os.listdir(D) if f.startswith(f'sphfit_c{C4}_k14')]
if _sph: ENT['sphfit'] = cached('sphfit', ent_file(f'{D}/{_sph[0]}'))
ENT['sals16'] = cached('sals16', ent_sals())
ENT['sals8'] = cached('sals8', ent_sals(K=8))
ENT['wals16'] = cached('wals16', ent_wals())
ENT['mnl'] = cached('mnl', ent_mnl('ftprod'))
ENT['avg_ft_sals'] = cached('avg_ft_sals', ent_avg(['ftprod', 'sals16'], 'ftprod'))
ENT['avg_ft_mnl'] = cached('avg_ft_mnl', ent_avg(['ftprod', 'mnl'], 'ftprod'))
ENT['avg_all'] = cached('avg_all', ent_avg(['ftprod', 'ft8', 'sals16', 'wals16', 'mnl'] + (['sphfit'] if _sph else []), 'ftprod'))
ENT['sals16s1'] = cached('sals16s1', ent_sals(seed=1))
ENT['sals16s2'] = cached('sals16s2', ent_sals(seed=2))
ENT['sals24'] = cached('sals24', ent_sals(K=24))
ENT['mnl_slow'] = cached('mnl_slow', ent_mnl('ftprod', epochs=6, lr=0.002))
ENT['avg_ft_sals3'] = cached('avg_ft_sals3', ent_avg(['ftprod', 'sals16', 'sals16s1', 'sals16s2'], 'ftprod'))
ENT['avg_sals3'] = cached('avg_sals3', ent_avg(['sals16', 'sals16s1', 'sals16s2'], 'ftprod'))
ENT['avg_ft_sals24'] = cached('avg_ft_sals24', ent_avg(['ftprod', 'sals24'], 'ftprod'))
ENT['avg_ft_sals_wals'] = cached('avg_ft_sals_wals', ent_avg(['ftprod', 'sals16', 'wals16'], 'ftprod'))
ENT['avg_ft_ft8_sals'] = cached('avg_ft_ft8_sals', ent_avg(['ftprod', 'ft8', 'sals16'], 'ftprod'))
def ent_wavg(a, b, wa):
    def f():
        R = unit(np.asarray(ENT[a](), np.float64)); g = n_item >= 10
        X = unit(np.asarray(ENT[b](), np.float64)); M = np.linalg.lstsq(X[g], R[g], rcond=None)[0]
        return wa * R + (1 - wa) * unit(X @ M)
    return f
ENT['sphfit'] = cached('sphfit', ent_file(f'{D}/sphfit_c{C4}_k14_lw.npy'))
ENT['avg_ft_ft8'] = cached('avg_ft_ft8', ent_avg(['ftprod', 'ft8'], 'ftprod'))
ENT['avg_ft_sph'] = cached('avg_ft_sph', ent_avg(['ftprod', 'sphfit'], 'ftprod'))
ENT['avg_sph_sals'] = cached('avg_sph_sals', ent_avg(['sphfit', 'sals16'], 'sphfit'))
for _w in (0.3, 0.7):
    ENT[f'wavg{_w}'] = cached(f'wavg{_w}', ent_wavg('ftprod', 'sals16', _w))
ENT['avg_sph_sals_s1'] = cached('avg_sph_sals_s1', ent_avg(['sphfit', 'sals16s1'], 'sphfit'))
ENT['avg_sph_sals_s2'] = cached('avg_sph_sals_s2', ent_avg(['sphfit', 'sals16s2'], 'sphfit'))
ENT['avg_sph_sals24'] = cached('avg_sph_sals24', ent_avg(['sphfit', 'sals24'], 'sphfit'))
ENT['avg_sph_ft'] = cached('avg_sph_ft', ent_avg(['sphfit', 'ftprod'], 'sphfit'))
ENT['avg_sph_ft_sals'] = cached('avg_sph_ft_sals', ent_avg(['sphfit', 'ftprod', 'sals16'], 'sphfit'))
for _w in (0.35, 0.65):
    ENT[f'swavg{_w}'] = cached(f'swavg{_w}', ent_wavg('sphfit', 'sals16', _w))
for _e in (2, 4, 8, 32):
    ENT[f'ftlw_e{_e}'] = cached(f'ftlw_e{_e}', ent_file(f'{D}/ft_c{C4}_k14_r0.4_c0.35_e{_e}_lw0.3.npz'))
for _cu in ('none', 'true', 'plugin'):
    ENT[f'sphcu_{_cu}'] = cached(f'sphcu_{_cu}', ent_file(f'{O}/sphfit_c{C4}_k14_lw_cu{_cu}.npy'))
for _f in sorted(os.listdir(O)):   # C6: every sphcu output (E1/E2 arms, H4 init) as an entrant
    if _f.startswith(f'sphfit_c{C4}_k14_lw_cu') and '_qw' in _f:
        ENT[_f[len(f'sphfit_c{C4}_k14_lw_'):-4]] = ent_file(f'{O}/{_f}')
ENT['truth'] = lambda: Vt

sel = os.environ.get('ENT', ','.join(ENT)).split(',')
res = []
for e in sel:
    if e not in ENT: log(f'skip {e} (not available)'); continue
    res.append(score(e, ENT[e]()))
json.dump(res, open(f'{O}/tourney.json', 'w'), indent=1)
b = next((r for r in res if r['name'] == 'ftprod'), res[0])
print(f"\nentrant, k, item cos 1-10 / 11-30 / 31+, user cos 1-5 / 6-20 / 21+, d(item 1-10) vs {b['name']}")
for r in res:
    print(f"{r['name']:14s} {r['k']:2d}  {r['i1']:.4f} {r['i11']:.4f} {r['i31']:.4f}  {r['u1']:.4f} {r['u6']:.4f} {r['u21']:.4f}  {r['i1'] - b['i1']:+.4f}")
