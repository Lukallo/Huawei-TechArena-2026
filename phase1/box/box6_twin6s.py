# magpie cycle 4: verbatim copy of origin/adarsh-p-p-pushed-that docs/R5_LOOP/diag/r6_twin3.py (twin v3); only OUT/json paths and the common import renamed.
# Discoverer round 6: twin v3 (Q21). Fit the generator on real data, simulate it on the real timeline, calibrate.
# Sampler: 20 item groups (k-means on the all-train impression SVD); slots i.i.d. g ~ pi_u (Dirichlet posterior draw
#   given the user's real group counts, alpha fitted by Dirichlet-multinomial ML); item within g ~ w_i *
#   exp(kappa * e_u.(f_i - m_g)) (SIR, 24 proposals); re-show slot with rate(L) from the visible last-20, rank ~ rho;
#   no duplicates in a slate.
# Choice: 11-way MNL, z = beta*U.V + a*log(pi_u(g)/p(g)) + b*e_u.(f_i - m_g) + gamma*rep; outside c_u = c0 + sigma*z_u
#   (z_u by rank of the user's real has-click rate). Warm-up: one forced-choice pseudo-slate (same sampler) per real
#   warm-up click, real timestamps. Train events: real users, timestamps, slate size 10.
# Calibration: kappa by the within-group exposure shift ([B] of r5_agents.py: +0.0567); (c0, gamma, sigma) by
#   has-click, repeat CTR and between-user has-click excess variance (analytic, on the simulated slates);
#   (beta, a, b) by indirect inference on the [B]-frame within-event AUCs (taste, e.m_g, e.(f-m_g)).
# Run from the repo root.  Writes data/twin_v3/twin.npz and docs/R5_LOOP/diag/r6_twin3.json
import os, sys, json, numpy as np
from scipy.optimize import least_squares, minimize_scalar
from scipy.special import gammaln
from scipy.stats import norm
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from mg_c4_twin3_common import *

OUT = os.environ.get('TWIN_OUT', 'work_c4/twin3'); os.makedirs(OUT, exist_ok=True)
rng = np.random.default_rng(int(os.environ.get('TWIN_SEED', 6)))
guard('start')
R = load_real(); cand, Yr, eu, ets, hoff, hitem, hts = (R[k] for k in ('cand', 'Y', 'eu', 'ets', 'hoff', 'hitem', 'hts'))
nE = len(eu); Yb = Yr.astype(bool)
# osprey R66 twin v4: latent item quality q_i = QS * z_i in every utility, z ~ N(0,1) (seed TWIN_QSEED), optionally correlated
# (QRHO) with the item's standardised log impression count in the slates (a sampler input, not a click outcome). QS=0 = v3.
QS = float(os.environ.get('TWIN_QS', 0)); QRHO = float(os.environ.get('TWIN_QRHO', 0))
EMPTY = float(os.environ.get('TWIN_EMPTY', 0.0)); STATEL = float(os.environ.get('TWIN_STATE', 0.0))
TDC = float(os.environ.get('TWIN_DC', 2.0)); TDS = float(os.environ.get('TWIN_DS', 0.2))
WS = float(os.environ.get('TWIN_WS', 1))   # osprey v5: warm-up forced-choice utilities x WS (sharper warm-up histories)
_imp = np.log1p(np.bincount(cand.ravel().astype(np.int64), minlength=NI).astype(np.float64)); _imp = (_imp - _imp.mean()) / _imp.std()
_z = np.random.default_rng(int(os.environ.get('TWIN_QSEED', 66))).standard_normal(NI)
LNI = (QS * (QRHO * _imp + np.sqrt(1 - QRHO ** 2) * _z)).astype(np.float32); BI = 1.0
REPr, RNKr = rep_flags(cand, hoff, hitem); FRr = ~REPr; Lr = np.diff(hoff)
log(f'real: events {nE:,}; repeat slots {REPr.mean():.4f}; repeat CTR {Yr[REPr].mean():.4f}; has-click {Yb.any(1).mean():.4f}')

# ------------------------------------------------------------------ re-show model: rate by visible length, rank law
rate_real = np.array([REPr[Lr == L].mean() if (Lr == L).any() else 0 for L in range(21)])
rho = np.bincount(RNKr[(Lr == 20)[:, None] & REPr], minlength=21)[1:21].astype(float); rho /= rho.sum()
for L in (5, 10):
    rl = np.bincount(RNKr[(Lr == L)[:, None] & REPr], minlength=L + 1)[1:L + 1].astype(float)
    log(f'  rank law L={L}: real {np.round(rl / rl.sum(), 3)} vs truncated rho {np.round(rho[:L] / rho[:L].sum(), 3)}')
log(f'  repeat rate by L: {np.round(rate_real, 4)}')
log(f'  rho(L=20): {np.round(rho, 3)}')

# ------------------------------------------------------------------ groups, within-group rates, user mix
fu = np.repeat(eu, 10)[FRr.ravel()]; fi = cand[FRr]
Ga, laba, nia = basis(np.repeat(eu, 10), cand.ravel())
w_fresh = np.bincount(fi, minlength=NI).astype(float)
mg = group_means(Ga, laba, nia.astype(float))
nug = np.bincount(fu * K + laba[fi], minlength=NU * K).reshape(NU, K).astype(float)
pg = nug.sum(0) / nug.sum()
Etrue = unit(user_sum(fu, fi, Ga)).astype(F32)
del fu, fi
log(f'groups: sizes {np.bincount(laba, minlength=K)}; impression shares {np.round(pg, 3)}')
nu = nug.sum(1); okU = nu > 0
def dm_nll(la):
    al = np.exp(la) * pg
    return -(gammaln(al.sum()) - gammaln(al.sum() + nu[okU]) + (gammaln(al + nug[okU]) - gammaln(al)).sum(1)).sum()
la = minimize_scalar(dm_nll, bounds=(-2, 8), method='bounded').x; alpha0 = float(np.exp(la))
log(f'Dirichlet-multinomial concentration alpha0 {alpha0:.3f} (mean pi entropy check below)')
PI = rng.gamma(alpha0 * pg[None, :] + nug).astype(np.float64); PI /= PI.sum(1, keepdims=True); PI = np.maximum(PI, 1e-6)
LPI = np.log(PI / pg[None, :]).astype(F32); cumPI = np.cumsum(PI, 1).astype(F32); cumPI[:, -1] = 1.0
log(f'  true pi: mean max share {PI.max(1).mean():.3f}; real empirical (n>=200) {(nug[nu >= 200].max(1) / nu[nu >= 200]).mean():.3f}')

# ------------------------------------------------------------------ taste truth (as twin_ceiling.py)
Vf = np.load(f'data/ft_c{C4}_k14_r0.4_c0.35_e8.npz')['V']; Vc = Vf - Vf.mean(0)
V = unit(Vc @ np.linalg.svd(Vc, full_matrices=False)[2][:8].T).astype(F32); del Vf, Vc
Ev = np.load('data/eval.npz')
hu_all = np.r_[eu[np.repeat(np.arange(nE), np.diff(hoff))], Ev['e_user'].astype(np.int64)[np.repeat(np.arange(len(Ev['e_ts'])), np.diff(Ev['h_off']))]]
hi_all = np.r_[hitem, Ev['h_item'].astype(np.int32)]; ht_all = np.r_[hts, Ev['h_ts'].astype(np.int64)]
key = np.unique((hu_all * NI + hi_all) * 2**22 + (ht_all - ht_all.min()) // 60); del hu_all, hi_all
Lu = ((key // 2**22) // NI).astype(np.int64); Li = ((key // 2**22) % NI).astype(np.int32); Lts = (key % 2**22) * 60 + ht_all.min()
del key, ht_all, Ev
Qa = user_sum(Lu, Li, V)
sk = ~Yb; su = np.repeat(eu, 10).reshape(-1, 10)[sk]; si = cand[sk]
Qb = user_sum(su, si, V); del su, si, sk
nc = np.bincount(Lu, minlength=NU)[:, None]; ns = np.bincount(np.repeat(eu, 10)[~Yb.ravel()], minlength=NU)[:, None]
Ut = Qa / np.maximum(nc, 1) - 0.8 * (ns / (ns + 50)) * Qb / np.maximum(ns, 1)
nrm = np.linalg.norm(Ut, axis=1, keepdims=True); rnd = unit(rng.standard_normal((NU, 8)))
Ut = np.where(nrm > 1e-6, Ut / np.maximum(nrm, 1e-9), rnd).astype(F32); del Qa, Qb
_n = np.bincount(eu, minlength=NU); _k = np.bincount(eu, weights=Yb.any(1), minlength=NU)
_rate = (_k + 5 * (_k.sum() / max(_n.sum(), 1))) / (_n + 5)
ZU = norm.ppf((np.lexsort((rng.random(NU), -_rate)).argsort() + 0.5) / NU).astype(F32)
warm = Lts < T0; Wu, Wi, Wts = Lu[warm], Li[warm], Lts[warm]
log(f'warm-up clicks (deduplicated real log, ts < T0): {warm.sum():,} for {len(np.unique(Wu)):,} users')

# real targets
def excess_var(has, users):
    n = np.bincount(users, minlength=NU); k = np.bincount(users, weights=has, minlength=NU); ok = n >= 10
    r = k[ok] / n[ok]; return float(r.var() - np.mean(r * (1 - r) / (n[ok] - 1)))
def true_var(Pany, users):
    n = np.bincount(users, minlength=NU); k = np.bincount(users, weights=Pany, minlength=NU); ok = n >= 10
    return float((k[ok] / n[ok]).var())
tgt = dict(has=float(Yb.any(1).mean()), rep=float(Yr[REPr].mean()), xvar=excess_var(Yb.any(1).astype(float), eu),
           empty=float(Yb.any(1)[Lr == 0].mean()))
log(f'real targets {tgt}')
guard('after fit')

# ------------------------------------------------------------------ sampler
M_SIR = 24
gitems = [np.flatnonzero(laba == g) for g in range(K)]
gcum = [np.cumsum(w_fresh[it]) for it in gitems]
def draw_items(users, groups, kappa):
    out = np.empty(len(users), np.int32)
    for g in range(K):
        idx = np.flatnonzero(groups == g)
        for s in range(0, len(idx), 40000):
            j = idx[s:s + 40000]
            prop = gitems[g][np.minimum(np.searchsorted(gcum[g], rng.random((len(j), M_SIR)) * gcum[g][-1]), len(gitems[g]) - 1)]
            if kappa != 0:
                lt = kappa * (np.einsum('nd,nmd->nm', Etrue[users[j]], Ga[prop]) - (Etrue[users[j]] @ mg[g])[:, None])
                pick = np.argmax(lt + rng.gumbel(size=lt.shape), 1)
            else:
                pick = np.zeros(len(j), int)
            out[j] = prop[np.arange(len(j)), pick]
    return out
def draw_groups(users):
    g = np.empty(len(users), np.int8)
    for s in range(0, len(users), 500000):
        u = users[s:s + 500000]; g[s:s + 500000] = (cumPI[u] < rng.random(len(u))[:, None].astype(F32)).sum(1)
    return np.minimum(g, K - 1)
def sample_slates(users, kappa):
    """users: (n,) event users -> (n,10) items, no duplicate items within a slate."""
    uu = np.repeat(users, 10); C = draw_items(uu, draw_groups(uu), kappa).reshape(-1, 10)
    for _ in range(8):
        Cs = np.sort(C, 1); bad = np.flatnonzero((Cs[:, 1:] == Cs[:, :-1]).any(1))
        if not len(bad): break
        for r in bad:                                     # redraw the later duplicate positions
            seen = set();
            for k in range(10):
                if C[r, k] in seen: C[r, k] = -1
                else: seen.add(C[r, k])
        rr, kk = np.nonzero(C[bad] < 0); rr = bad[rr]
        C[rr, kk] = draw_items(users[rr], draw_groups(users[rr]), kappa)
    return C

def shiftB(C, FR, Gt, labt, nit):
    """r5_agents [B] exposure shift on day-4 first events (first day), fresh slots, users with >= 3 pre-C4 clicks."""
    m_ = group_means(Gt, labt, nit.astype(float)); mgl = (nit[:, None] * Gt).sum(0) / nit.sum()
    pe = np.flatnonzero(ets < C4); Eh = unit(user_sum(np.repeat(eu[pe], 10), C[pe].ravel(), Gt))
    vev = first_events(eu, ets, C4, C4 + DAY); U_ = eu[vev]; Cv = C[vev]; Lg = np.maximum(labt[Cv], 0)
    xs = np.einsum('bd,bkd->bk', Eh[U_], Gt[Cv]); xg = np.einsum('bd,bkd->bk', Eh[U_], m_[Lg]); xgl = (Eh[U_] @ mgl)[:, None]
    return Eh, vev, xs, xg, xgl, Lg

# kappa calibration (sampler only): real shift, then twin at kappa 0 and kappa 1, interpolate, verify
Eh_r, vev1, xs, xg, xgl, _ = shiftB(cand, FRr, Ga, laba, nia)
clk_pre = np.zeros(NU, int); kk_ = np.unique(Lu[(Lts < C4)] * NI + Li[(Lts < C4)]); np.add.at(clk_pre, kk_ // NI, 1)
hasq = clk_pre >= 3
okB = FRr[vev1] & hasq[eu[vev1]][:, None]
tgt['shift_in'] = float((xs - xg)[okB].mean()); tgt['shift_btw'] = float((xg - xgl)[okB].mean())
log(f"real [B] shift: within-group {tgt['shift_in']:+.4f}, between {tgt['shift_btw']:+.4f}")
del Eh_r, xs, xg, xgl
pre_users = eu
kap_res = {}
for kap in (0.0, 4.0):
    guard(f'kappa {kap}')
    C_ = sample_slates(eu, kap)
    Gt, labt, nit = basis(np.repeat(eu, 10), C_.ravel())
    _, vv, xs, xg, xgl, _ = shiftB(C_, None, Gt, labt, nit)
    okt = hasq[eu[vv]][:, None] & np.ones((1, 10), bool)
    kap_res[kap] = ((xs - xg)[okt].mean(), (xg - xgl)[okt].mean())
    log(f'  twin kappa {kap}: within-group shift {kap_res[kap][0]:+.4f}, between {kap_res[kap][1]:+.4f}')
    del C_, Gt
s0, s1 = kap_res[0.0][0], kap_res[4.0][0]
KAPPA = float(np.clip(4.0 * (tgt['shift_in'] - s0) / max(s1 - s0, 1e-6), 0, 30))
log(f'kappa fitted (linear in shift): {KAPPA:.2f}')

# ------------------------------------------------------------------ choice simulation, by user event rank
order = np.lexsort((ets, eu)); su_ = eu[order]; first_idx = np.r_[0, np.flatnonzero(su_[1:] != su_[:-1]) + 1]
rank = np.arange(nE) - np.repeat(first_idx, np.diff(np.r_[first_idx, nE])); o2 = np.argsort(rank, kind='stable')
round_ev = order[o2]; round_b = np.r_[0, np.cumsum(np.bincount(rank))]; del su_, o2
wo = np.lexsort((Wts, Wu)); Wu, Wi, Wts = Wu[wo], Wi[wo], Wts[wo]

def util(u, it, P):
    out = np.empty(len(u), F32)
    for s in range(0, len(u), 500000):
        uu, ii = u[s:s + 500000], it[s:s + 500000]; g = laba[ii]; Eu = Etrue[uu]
        out[s:s + 500000] = (P['beta'] * np.einsum('nd,nd->n', Ut[uu], V[ii]) + P['a'] * LPI[uu, g]
                             + P['b'] * np.einsum('nd,nd->n', Eu, Ga[ii] - mg[g]) + BI * LNI[ii])
    return out

def simulate(P, Cf, Cw, rate_used):
    """Cf: fresh slates for train events (nE,10); Cw: warm pseudo-slates. Returns the twin."""
    # warm-up: forced choice
    zw = util(np.repeat(Wu, 10), Cw.ravel(), P).reshape(-1, 10) * WS   # osprey R68/v5: warm-up utility scale TWIN_WS (1 = v4)
    wk = np.argmax(zw + rng.gumbel(size=zw.shape).astype(F32), 1); wclk = Cw[np.arange(len(Cw)), wk]
    H = np.full((NU, 20), -1, np.int32); Lh = np.zeros(NU, np.int64)
    cnt = np.bincount(Wu, minlength=NU); endp = np.cumsum(cnt); pos = np.arange(len(Wu)) - (endp - cnt)[Wu]
    keep = pos >= cnt[Wu] - 20; slot = 20 - (cnt[Wu] - pos); H[Wu[keep], slot[keep]] = wclk[keep]; Lh = np.minimum(cnt, 20)
    C = Cf.copy(); zb = util(np.repeat(eu, 10), C.ravel(), P).reshape(-1, 10)
    pT = np.zeros((nE, 10), F32); yT = np.zeros((nE, 10), np.int8); rep = np.zeros((nE, 10), bool); Lev = np.zeros(nE, np.int8)
    rnk = np.zeros((nE, 10), np.int8)
    cr = np.ones((21, 20));
    for L in range(1, 21): cr[L, :L] = np.cumsum(rho[:L]) / rho[:L].sum()
    cu_all = (P['c0'] + P['sigma'] * ZU).astype(F32)
    estate = np.minimum(np.bincount(Wu, minlength=NU) * TDC, 5.0).astype(F32) if STATEL else None
    for k in range(len(round_b) - 1):
        ev = round_ev[round_b[k]:round_b[k + 1]]; u = eu[ev]; L = Lh[u]
        rs = (rng.random((len(ev), 10)) < rate_used[L][:, None]) & (L[:, None] > 0)
        rr, kk = np.nonzero(rs)
        if len(rr):
            r = 1 + (cr[L[rr]] < rng.random(len(rr))[:, None]).sum(1); r = np.minimum(r, L[rr])
            item = H[u[rr], 20 - r]
            okk = ~(C[ev[rr]] == item[:, None]).any(1)
            pair = ev[rr].astype(np.int64) * NI + item; _, fst = np.unique(pair, return_index=True)
            uniq = np.zeros(len(rr), bool); uniq[fst] = True; okk &= uniq
            rr, kk, item = rr[okk], kk[okk], item[okk]
            C[ev[rr], kk] = item; zb[ev[rr], kk] = util(u[rr], item, P)
        Cv = C[ev]; Hu = H[u]; eq = Cv[:, :, None] == Hu[:, None, :]
        rp = eq.any(2); rep[ev] = rp; Lev[ev] = L
        rnk[ev] = np.where(rp, 1 + np.argmax(eq[:, :, ::-1], 2), 0)
        z = zb[ev] + P['gamma'] * rp; cu = cu_all[u] - STATEL * estate[u] + EMPTY * (L == 0) if STATEL else cu_all[u] + EMPTY * (L == 0)
        mx = np.maximum(z.max(1), cu); ez = np.exp(z - mx[:, None]); den = ez.sum(1) + np.exp(cu - mx)
        p = ez / den[:, None]; pT[ev] = p
        cs = np.cumsum(p, 1); ur = rng.random(len(ev))[:, None]; kc = (cs < ur).sum(1); hit = kc < 10
        ec = ev[hit]; yT[ec, kc[hit]] = 1
        uc = u[hit]; itc = C[ec, kc[hit]]
        if STATEL:
            estate[uc] = np.minimum(5.0, estate[uc] + TDC)
            miss = u[~hit]; estate[miss] = np.maximum(0.0, estate[miss] - TDS)
        H[uc, :-1] = H[uc, 1:]; H[uc, -1] = itc; Lh[uc] = np.minimum(Lh[uc] + 1, 20)
    return dict(C=C, zb=zb, p=pT, y=yT, rep=rep, Lev=Lev, rnk=rnk, wclk=wclk)

def calib_c(S, P):
    """Analytic (c0, gamma, sigma) on the simulated slates (rep fixed)."""
    zb, rep = S['zb'], S['rep']
    def mom(x):
        c0, g, sg = x; z = zb + g * rep; cu = (c0 + sg * ZU)[eu]
        mx = np.maximum(z.max(1), cu); ez = np.exp(z - mx[:, None]); den = ez.sum(1) + np.exp(cu - mx); p = ez / den[:, None]
        pa = p.sum(1); return np.array([pa.mean() - tgt['has'], p[rep].mean() - tgt['rep'], 10 * (true_var(pa, eu) - tgt['xvar'])])
    x = least_squares(mom, [P['c0'], P['gamma'], P['sigma']], bounds=([-5, -3, 0.01], [15, 6, 3])).x
    return dict(P, c0=float(x[0]), gamma=float(x[1]), sigma=float(x[2]))

def measureB(S, Vhat, G_, lab_, ni_):
    """[B]-frame within-event AUCs on the simulated (or real) data: taste Q.V (unit sum of pre-C4 clicked V),
    e.f, e.m_g, e.(f-m_g); fresh slots of day-4 first-day first events, users with >= 3 pre-C4 clicks."""
    C, Y, rp, cl_u, cl_i = S['C'], S['y'].astype(bool), S['rep'], S['cl_u'], S['cl_i']
    Eh, vv, xs, xg, xgl, Lg = shiftB(C, None, G_, lab_, ni_)
    kk = np.unique(cl_u * NI + cl_i); cu_, ci_ = kk // NI, kk % NI
    Q = unit(user_sum(cu_, ci_, Vhat)); hq = np.bincount(cu_, minlength=NU) >= 3
    U_ = eu[vv]; Cv = C[vv]; ok = (~rp[vv]) & hq[U_][:, None]; Yv = Y[vv]
    tq = np.einsum('bd,bkd->bk', Q[U_], Vhat[Cv])
    return dict(taste=within_auc(tq, Yv, ok), ef=within_auc(xs, Yv, ok), grp=within_auc(xg, Yv, ok), win=within_auc(xs - xg, Yv, ok),
                shift_in=float((xs - xg)[ok].mean()), shift_btw=float((xg - xgl)[ok].mean()))

# real [B] measures with the same code
pre = Lts < C4
Sreal = dict(C=cand, y=Yr, rep=REPr, cl_u=Lu[pre], cl_i=Li[pre])
tgtB = measureB(Sreal, V, Ga, laba, nia); log(f'real [B] AUCs: {tgtB}')
del Sreal

# noisy-truth item vectors for the twin's estimator (cos ~0.833 with truth, the ft-on-twin level of 5b T3)
def noisy(V, c_target, seed):
    r = np.random.default_rng(seed); Nz = r.standard_normal(V.shape).astype(F32)
    lo, hi = 0.0, 3.0
    for _ in range(30):
        s = (lo + hi) / 2; c = (unit(V + s * Nz / np.sqrt(8)) * V).sum(1).mean()
        lo, hi = (s, hi) if c > c_target else (lo, s)
    return unit(V + s * Nz / np.sqrt(8)).astype(F32)
Vhat = noisy(V, float(os.environ.get('TWIN_VHC', 0.833)), 11 + int(os.environ.get('TWIN_SEED', 6)) - 6)
log(f'Vhat cos with truth {(Vhat * V).sum(1).mean():.4f}')

guard('before choice calibration')
Cf = sample_slates(eu, KAPPA); Cw = sample_slates(Wu, KAPPA)
log(f'slates drawn (kappa {KAPPA:.2f}): train {Cf.shape}, warm {Cw.shape}')
Gt, labt, nit = basis(np.repeat(eu, 10), Cf.ravel())        # twin basis for the [B] frame (fresh draws; re-shows 2.6%)
P = dict(beta=5.75, a=0.5, b=1.0, gamma=0.3, c0=2.8, sigma=0.6); rate_used = rate_real.copy()
hist = []
for it in range(6):
    guard(f'iter {it}')
    S = simulate(P, Cf, Cw, rate_used)
    P = calib_c(S, P)
    S = simulate(P, Cf, Cw, rate_used); Psim = dict(P)
    hitE = S['y'].any(1); ce = np.flatnonzero(hitE); ck = S['y'][ce].argmax(1)
    S['cl_u'] = np.r_[Wu, eu[ce]]; S['cl_i'] = np.r_[S['wclk'], S['C'][ce, ck]]; S['cl_t'] = np.r_[Wts, ets[ce]]
    pre_ = S['cl_t'] < C4; S2 = dict(S, cl_u=S['cl_u'][pre_], cl_i=S['cl_i'][pre_])
    mB = measureB(S2, Vhat, Gt, labt, nit)
    has = S['y'].any(1).mean(); rctr = S['y'][S['rep']].mean(); rsh = S['rep'].mean()
    rep_by_L = np.array([S['rep'][S['Lev'] == L].mean() if (S['Lev'] == L).any() else 0 for L in range(21)])
    hist.append(dict(it=it, P=dict(P), mB=mB, has=float(has), rctr=float(rctr), rsh=float(rsh)))
    log(f'iter {it}: P {json.dumps({k: round(v, 3) for k, v in P.items()})}')
    log(f'   twin  has {has:.4f} (real {tgt["has"]:.4f})  repeat CTR {rctr:.4f} ({tgt["rep"]:.4f})  repeat slots {rsh:.4f} ({REPr.mean():.4f})')
    log(f'   [B] twin {json.dumps({k: round(v, 4) for k, v in mB.items()})}')
    log(f'   [B] real {json.dumps({k: round(v, 4) for k, v in tgtB.items()})}')
    done = (abs(mB['taste'] - tgtB['taste']) < 0.002 and abs(mB['grp'] - tgtB['grp']) < 0.0015
            and abs(mB['win'] - tgtB['win']) < 0.0015 and abs(rsh - REPr.mean()) < 0.001)
    if done or it == 5: break
    # updates: (AUC - 0.5) roughly proportional to the coefficient for the weak exposure terms; taste by power law
    P['a'] = float(np.clip(P['a'] * (tgtB['grp'] - .5) / max(mB['grp'] - .5, 0.002), 0, 5))
    P['b'] = float(np.clip(P['b'] * (tgtB['win'] - .5) / max(mB['win'] - .5, 0.002), 0, 10)) if tgtB['win'] > 0.5 else 0.0
    P['beta'] = float(P['beta'] * ((tgtB['taste'] - .5) / (mB['taste'] - .5)) ** 2.0)
    rate_used = np.clip(rate_used * np.where(rep_by_L > 0, rate_real / np.maximum(rep_by_L, 1e-6), 1), 0, 0.5)

if STATEL:
    # final outside-constant calibration for the engagement state AND empty-history users (calib_c has neither)
    def probe_c0(P_, lo, hi, n=5):
        for _ in range(n):
            mid = (lo + hi) / 2.0
            St = simulate(dict(P_, c0=mid), Cf, Cw, rate_used); h = float(St['y'].any(1).mean())
            log(f'   state c0 probe {mid:.3f}: has {h:.4f} (target {tgt["has"]:.4f})')
            if h > tgt['has']: lo = mid
            else: hi = mid
        return (lo + hi) / 2.0
    P['c0'] = probe_c0(P, P['c0'] - 2.0, P['c0'] + 12.0)
    for it_e in range(3):
        lo, hi = EMPTY - 8.0, EMPTY + 4.0
        for _ in range(5):
            mid = (lo + hi) / 2.0; EMPTY = mid
            St = simulate(P, Cf, Cw, rate_used); Le = St['Lev']; he = float(St['y'].any(1)[Le == 0].mean())
            log(f'   empty probe {mid:.3f}: empty_has {he:.4f} (target {tgt["empty"]:.4f})')
            if he > tgt['empty']: lo = mid
            else: hi = mid
        EMPTY = (lo + hi) / 2.0
        P['c0'] = probe_c0(P, P['c0'] - 2.0, P['c0'] + 2.0)
        St = simulate(P, Cf, Cw, rate_used); Le = St['Lev']
        log(f'   state iter {it_e}: c0 {P["c0"]:.3f} empty {EMPTY:.3f} has {float(St["y"].any(1).mean()):.4f}'
            f' empty_has {float(St["y"].any(1)[Le == 0].mean()):.4f}')
    Psim = dict(P)
    S = simulate(P, Cf, Cw, rate_used)
    hitE = S['y'].any(1); ce = np.flatnonzero(hitE); ck = S['y'][ce].argmax(1)
    S['cl_u'] = np.r_[Wu, eu[ce]]; S['cl_i'] = np.r_[S['wclk'], S['C'][ce, ck]]; S['cl_t'] = np.r_[Wts, ets[ce]]
    log(f'   final state c0 {P["c0"]:.3f} empty {EMPTY:.3f}: has {S["y"].any(1).mean():.4f}'
        f' empty_has {float(S["y"].any(1)[S["Lev"] == 0].mean()):.4f}')
np.savez(f'{OUT}/twin.npz', C=S['C'], y=S['y'], p=S['p'], rep=S['rep'], Lev=S['Lev'], rnk=S['rnk'],
         cl_u=S['cl_u'], cl_i=S['cl_i'], cl_t=S['cl_t'], Cw=Cw, Wu=Wu, Wts=Wts, wclk=S['wclk'])
np.savez(f'{OUT}/truth.npz', Q=LNI, U=Ut, V=V, Vhat=Vhat, PI=PI.astype(F32), LPI=LPI, pg=pg, E=Etrue, G=Ga, lab=laba, mg=mg,
         w=w_fresh, ZU=ZU, rate_used=rate_used, rho=rho, params=json.dumps(dict(Psim, kappa=KAPPA, alpha0=alpha0, qs=QS, qrho=QRHO, ws=WS)))
json.dump(dict(P=Psim, kappa=KAPPA, alpha0=alpha0, tgt=tgt, tgtB=tgtB, kap_res={str(k): v for k, v in kap_res.items()},
               hist=hist, rate_real=rate_real.tolist(), rate_used=rate_used.tolist()),
          open(f'{OUT}/r6_twin3.json', 'w'), indent=1, default=float)
guard('end'); log('saved')
