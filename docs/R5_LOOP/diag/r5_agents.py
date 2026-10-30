# Discoverer round 5: the ~20 exposure groups as "agents competing for attention". How does the sampler build a
# slate from the agents, and does the choice rule treat agents as nests?
#  A slot allocation: do several fresh slots of one slate come from the same group more (bundles) or less (one slot
#    per agent, auction) than a within-user-day permutation null that keeps the user's group mix exactly?
#    Adjacent slot positions vs distant ones.
#  B agent selection rule: given the group, is the shown item picked by the user's taste or by the user's
#    continuous exposure position, or at the group's impression rate? (shown item minus the group's w-weighted mean)
#  C nested logit by group in choice (VAL_DAY=4 clicked events): fit lambda on top of the production score, plus
#    same-group vs other-group competitor terms; null = one multinomial draw per slate from the fitted base MNL
#  D user x group affinity in choice beyond exposure (click share over impression share), same frame and null
#  E has-click vs the slate's group composition (20 group counts, pi match, distinct groups), multinomial null
#  F val vs eval slates: group structure, re-show rate, pi match by delay
import time, numpy as np, scipy.sparse as sp
from scipy.sparse.linalg import svds
from scipy.optimize import minimize
from sklearn.cluster import KMeans
from sklearn.metrics import roc_auc_score as AUC
from sklearn.linear_model import Ridge, LogisticRegression
t0 = time.time(); T0, DAY = 1737331200, 86400; C4 = T0 + 4 * DAY; NU, NI = 54456, 50000; F32 = np.float32; K = 20
unit = lambda A: A / (np.linalg.norm(A, axis=-1, keepdims=True) + 1e-9)
lg = lambda p: np.log(np.clip(p, 1e-6, 1 - 1e-6) / (1 - np.clip(p, 1e-6, 1 - 1e-6)))
T = np.load('data/train.npz')
r_item = T['r_item'].astype(np.int64); r_ev = T['r_ev']; ets = T['e_ts']; eu = T['e_user'].astype(np.int64); nE = len(ets)
o2 = np.argsort(r_ev, kind='stable'); cand = r_item[o2].reshape(-1, 10); ycl = T['r_click'][o2].reshape(-1, 10).astype(bool)
assert (r_ev[o2].reshape(-1, 10) == np.arange(nE)[:, None]).all(); del o2
hev = np.repeat(np.arange(nE), np.diff(T['h_off'])); hi_ = T['h_item'].astype(np.int64); hts = T['h_ts']
HKE = np.unique(hev * NI + hi_)                                   # (event, history item)
FR = ~np.isin(np.arange(nE)[:, None] * NI + cand, HKE)              # fresh slot = not in the event's visible history
del HKE
hk_u = eu[hev] * NI + hi_; del hev, hi_
print(f'train events {nE:,}; fresh slot share {FR.mean():.4f}  [{time.time()-t0:.0f}s]', flush=True)

def basis(evsel, extra=None):
    Iu = np.repeat(eu[evsel], 10); Ii = cand[evsel].ravel()
    if extra is not None: Iu = np.r_[Iu, extra[0]]; Ii = np.r_[Ii, extra[1]]
    key = np.unique(Iu * NI + Ii); M = sp.csr_matrix((np.ones(len(key), F32), (key // NI, key % NI)), shape=(NU, NI))
    rr = np.asarray(M.sum(1)).ravel(); cc = np.asarray(M.sum(0)).ravel()
    _, s, Vt = svds((sp.diags(1 / np.maximum(rr, 1) ** .5) @ M @ sp.diags(1 / np.maximum(cc, 1) ** .5)).astype(np.float64), k=24, random_state=0)
    o = np.argsort(-s); G = unit(unit(Vt[o].T * np.sqrt(s[o]))[:, 1:]).astype(F32)
    ni = np.bincount(Ii, minlength=NI)
    km = KMeans(K, n_init=3, random_state=0).fit(G[np.argsort(-ni)[:8000], :19]); Cn = unit(km.cluster_centers_)
    lab = (G[:, :19] @ Cn.T).argmax(1); lab[ni == 0] = -1
    return G, lab, ni, Iu, Ii

# ======================= all-train basis (sampler-side tests A, B, F)
Ga, laba, nia, _, _ = basis(np.arange(nE))
print(f'all-train basis done; labelled items {np.sum(laba >= 0):,}  [{time.time()-t0:.0f}s]', flush=True)
day = ((ets - T0) // DAY).astype(np.int64)
L = laba[cand]                                                     # (nE,10)

print('\n[A] slot allocation: same-group rate among fresh slot pairs; null = shuffle fresh items within user-day')
rng = np.random.default_rng(0)
ukey = eu * 8 + day; cnt_ud = np.bincount(ukey, minlength=NU * 8); okev = (day >= 1) & (cnt_ud[ukey] >= 3)
m = (FR & okev[:, None]).ravel(); idx = np.flatnonzero(m); kk = np.repeat(ukey, 10)[idx]
o1 = np.argsort(kk, kind='stable'); o2 = np.lexsort((rng.random(len(idx)), kk))
Ln = L.ravel().copy(); Ln[idx[o1]] = L.ravel()[idx[o2]]; Ln = Ln.reshape(-1, 10); del o1, o2, kk, idx
def pairstats(LL, ev):
    Fm = FR[ev] & (LL[ev] >= 0); Lm = np.where(Fm, LL[ev], -1)
    oh = np.zeros((len(Lm), K)); r_ = np.repeat(np.arange(len(Lm)), 10)[Fm.ravel()]; np.add.at(oh, (r_, Lm.ravel()[Fm.ravel()]), 1)
    n = oh.sum(1); ok = n >= 2
    same = (oh * (oh - 1)).sum(1)[ok] / (n * (n - 1))[ok]; dist = (oh > 0).sum(1)[ok]; mx = oh.max(1)[ok]
    adj = []; far = []
    for k in range(9):
        b = Fm[:, k] & Fm[:, k + 1]; adj.append((Lm[b, k] == Lm[b, k + 1]).mean())
    for k in range(5):
        b = Fm[:, k] & Fm[:, k + 5]; far.append((Lm[b, k] == Lm[b, k + 5]).mean())
    return same.mean(), dist.mean(), np.bincount(mx.astype(int), minlength=11)[1:7] / ok.sum(), np.mean(adj), np.mean(far), (n[ok] / 1).mean()
for nm, LL in (('real', L), ('null', Ln)):
    sm, ds, mxd, ad, fa, nn = pairstats(LL, okev)
    print(f'  {nm}: events {okev.sum():,} fresh slots/ev {nn:.2f}  P(same group | pair) {sm:.4f}  distinct groups {ds:.3f}  '
          f'max-mult dist(1..6) {np.round(mxd, 4)}  adjacent-pos same {ad:.4f}  distance-5 same {fa:.4f}', flush=True)
# per-position group composition: is the slot order informative (first slots = user's main agent?)
pi_u = np.bincount(np.repeat(eu, 10)[(L >= 0).ravel()] * K + L.ravel()[(L >= 0).ravel()], minlength=NU * K).reshape(NU, K).astype(float)
pi_u = (pi_u + 1) / (pi_u.sum(1, keepdims=True) + K)
rank_g = np.argsort(np.argsort(-pi_u, 1), 1)                       # 0 = user's top group
rk = np.where(L >= 0, rank_g[eu[:, None], np.maximum(L, 0)], -1)
print('  share of fresh slots from the user\'s top-1 / top-3 group (all-train pi), by slot position:')
print('   ', ' '.join(f'{k}:{(rk[:, k][FR[:, k] & (rk[:, k] >= 0)] == 0).mean():.3f}/{(rk[:, k][FR[:, k] & (rk[:, k] >= 0)] < 3).mean():.3f}' for k in range(10)))
print(f'  repeat slots by position: ' + ' '.join(f'{(~FR[:, k]).mean():.3f}' for k in range(10)))
print(f'  CTR by position (fresh): ' + ' '.join(f'{ycl[:, k][FR[:, k]].mean():.4f}' for k in range(10)), f'[{time.time()-t0:.0f}s]', flush=True)

print('\n[B] agent selection rule within group (VAL_DAY=4 first events, fresh slots, all-train groups)')
vev = np.flatnonzero((ets >= C4) & (ets < C4 + DAY)); vev = vev[np.unique(eu[vev], return_index=True)[1]]
U_ = eu[vev]; Cv = cand[vev]; Yv = ycl[vev]; Fv = FR[vev] & (L[vev] >= 0); Lv = L[vev]
Vf = np.load(f'data/ft_c{C4}_k14_r0.4_c0.35_e8.npz')['V']; Vc = Vf - Vf.mean(0); V = unit(Vc @ np.linalg.svd(Vc, full_matrices=False)[2][:8].T).astype(F32)
hk_c = np.unique(hk_u[hts < C4]); cu, ci = hk_c // NI, hk_c % NI
Q = np.zeros((NU, 8)); np.add.at(Q, cu, V[ci]); Q = unit(Q); hasq = np.bincount(cu, minlength=NU) >= 3
pe4 = np.flatnonzero(ets < C4); Iu4 = np.repeat(eu[pe4], 10); Ii4 = cand[pe4].ravel()
Eh = np.zeros((NU, 23)); np.add.at(Eh, Iu4, Ga[Ii4]); Eh = unit(Eh)              # pre-cutoff exposure position (no own slate)
w = nia.astype(float); W = np.bincount(np.maximum(laba, 0), w * (laba >= 0), K)
mv = np.zeros((K, 8)); mf = np.zeros((K, 23))
for g in range(K):
    s_ = laba == g; mv[g] = (w[s_, None] * V[s_]).sum(0) / W[g]; mf[g] = (w[s_, None] * Ga[s_]).sum(0) / W[g]
mvu = np.zeros((K, 8)); mfu = np.zeros((K, 23))
for g in range(K):
    s_ = (laba == g) & (nia > 0); mvu[g] = V[s_].mean(0); mfu[g] = Ga[s_].mean(0)
mglob_v = (w[:, None] * V).sum(0) / w.sum(); mglob_f = (w[:, None] * Ga).sum(0) / w.sum()
ok = Fv & hasq[U_][:, None]; Lg = np.maximum(Lv, 0)
t_shown = np.einsum('bd,bkd->bk', Q[U_], V[Cv]); t_grp = np.einsum('bd,bkd->bk', Q[U_], mv[Lg]); t_grpu = np.einsum('bd,bkd->bk', Q[U_], mvu[Lg])
x_shown = np.einsum('bd,bkd->bk', Eh[U_], Ga[Cv]); x_grp = np.einsum('bd,bkd->bk', Eh[U_], mf[Lg]); x_glob = Eh[U_] @ mglob_f
def mt(d): d = d[ok]; return f'{d.mean():+.4f} (se {d.std() / np.sqrt(len(d)):.4f}, sd {d.std():.3f})'
print(f'  slots {ok.sum():,}')
print(f'  taste q.v: shown - group w-mean {mt(t_shown - t_grp)} | shown - group uniform-mean {mt(t_shown - t_grpu)} | group w-mean - global {mt(t_grp - (Q[U_] @ mglob_v)[:, None])}')
print(f'  exposure e.f: shown - group w-mean {mt(x_shown - x_grp)} | group w-mean - global {mt(x_grp - x_glob[:, None])}')
# does the within-group part of exposure carry click signal beyond the group?  within-event AUC on fresh rows
def within(Sc, M0):
    okk = ((Yv & M0).sum(1) == 1) & ((M0 & ~Yv).sum(1) > 0); s_, y, mm = Sc[okk], Yv[okk], M0[okk]
    sc = s_[y & mm][:, None]; neg = mm & ~y
    return ((((s_ < sc) & neg).sum(1) + 0.5 * ((s_ == sc) & neg).sum(1)) / neg.sum(1)).mean()
print(f'  within-event AUC (fresh, clicked): e.f shown {within(x_shown, ok):.4f} | group part e.m_g {within(x_grp, ok):.4f} | within-group part e.(f-m_g) {within(x_shown - x_grp, ok):.4f}')
print(f'                                    taste shown {within(t_shown, ok):.4f} | taste within-group part {within(t_shown - t_grp, ok):.4f} | taste group part {within(t_grp, ok):.4f}  [{time.time()-t0:.0f}s]', flush=True)
# within-group popularity: is the shown item's within-group impression rate tilted by the user? (pick prob vs w_i)
lw = np.log(w[Cv] / W[Lg])
print(f'  log within-group impression share of shown item: mean {lw[ok].mean():.3f}; within-event AUC of it (fresh) {within(lw, ok):.4f}', flush=True)
del Eh, pi_u, rank_g, rk, Ln

# ======================= day-4 basis + val slates (choice-side tests C, D, E)
R = np.load('data/pt2tsf20_Rva.npy'); y = np.load('data/pt2tsf20_yva.npy').astype(bool)
p = np.load('data/pt2tsf20_pva_lgb.npy').astype(np.float64); bag = np.load('data/pt2tsx24e_pva_bag.npy').astype(np.float64)
assert (np.load('data/pt2tsx24e_Rva.npy') == R).all()
rv_ev = r_ev[R].reshape(-1, 10)[:, 0]; it = r_item[R].reshape(-1, 10); U = eu[rv_ev]; Y = y.reshape(-1, 10); P = p.reshape(-1, 10)
assert (cand[rv_ev] == it).all()
G4, lab4, ni4, Iu4b, Ii4b = basis(pe4, (np.repeat(U, 10), it.ravel()))
print(f'\nday-4 basis (pre-cutoff + val slates) done; val events {len(U):,}  AUC tsf20 {AUC(y, p):.5f} bag {AUC(y, bag):.5f}  [{time.time()-t0:.0f}s]', flush=True)
Lc = lab4[it]; Lc0 = np.maximum(Lc, 0)
gi = np.bincount(Iu4b * K + np.maximum(lab4[Ii4b], 0), minlength=NU * K).reshape(NU, K).astype(float)
pg = gi.sum(0) / gi.sum(); pi_imp = (gi + 5 * pg) / (gi.sum(1, keepdims=True) + 5)
gc = np.bincount(cu * K + np.maximum(lab4[ci], 0), minlength=NU * K).reshape(NU, K).astype(float)
pi_clk = (gc + 3 * pi_imp) / (gc.sum(1, keepdims=True) + 3)
q = (U[:, None], Lc0)
l_imp = np.log(pi_imp[q] / pg[Lc0]); l_clk = np.log(pi_clk[q] / pg[Lc0]); l_rel = np.log(pi_clk[q] / pi_imp[q])
same = (Lc[:, :, None] == Lc[:, None, :]); same[:, np.arange(10), np.arange(10)] = False
n_same = same.sum(2).astype(float)
probit = lambda r: lg(np.clip(r, 1e-6, 1 - 1e-6))
base = {'tsf20 logit p': lg(P), 'Q11 bag (logit rank)': probit(bag).reshape(-1, 10)}
clk = Y.sum(1) == 1; half = (U * 2654435761 % 1000003) % 2 == 0
win = Y.argmax(1)

def cl_fit(X, wi, sel, beta0=None):
    Xs, ws = X[sel], wi[sel]; nb = Xs.shape[2]
    def f(b):
        z = Xs @ b; z = z - z.max(1, keepdims=True); e = np.exp(z); S = e.sum(1); pr = e / S[:, None]
        ll = z[np.arange(len(z)), ws] - np.log(S); g = Xs[np.arange(len(z)), ws] - np.einsum('bk,bkd->bd', pr, Xs)
        return -ll.sum(), -g.sum(0)
    r = minimize(f, np.zeros(nb) if beta0 is None else beta0, jac=True, method='L-BFGS-B'); return r.x
def cl_eval(X, b, wi, sel):
    z = X[sel] @ b; z = z - z.max(1, keepdims=True); ll = z[np.arange(len(z)), wi[sel]] - np.log(np.exp(z).sum(1))
    s_ = z; yy = np.zeros_like(s_, bool); yy[np.arange(len(z)), wi[sel]] = True; sc = s_[yy][:, None]
    au = ((((s_ < sc) & ~yy).sum(1) + 0.5 * ((s_ == sc) & ~yy).sum(1)) / 9).mean()
    return ll.mean(), au
def nested_nll(th, s, Lg_, wi, sel):
    a, lam = th[0], np.exp(th[1]); v = a * s[sel] / lam; v = v - v.max(1, keepdims=True); ev_ = np.exp(v)
    oh = np.zeros((sel.sum(), 10, K)); oh[np.arange(sel.sum())[:, None], np.arange(10)[None], Lg_[sel]] = 1
    Sg = np.einsum('bk,bkg->bg', ev_, oh); Sgi = np.einsum('bkg,bg->bk', oh, Sg)
    lp = np.log(ev_) + (lam - 1) * np.log(Sgi) - np.log((np.where(Sg > 0, Sg, 1) ** lam * (Sg > 0)).sum(1))[:, None]
    return -lp[np.arange(sel.sum()), wi[sel]].sum(), lp
def fit_nested(s, Lg_, wi, sel):
    r = minimize(lambda th: nested_nll(th, s, Lg_, wi, sel)[0], np.array([1.0, 0.0]), method='Nelder-Mead', options={'xatol': 1e-4, 'fatol': 1e-3, 'maxiter': 400})
    return r.x
def nested_auc(th, s, Lg_, wi, sel):
    _, lp = nested_nll(th, s, Lg_, wi, sel); yy = np.zeros_like(lp, bool); yy[np.arange(len(lp)), wi[sel]] = True; sc = lp[yy][:, None]
    return ((((lp < sc) & ~yy).sum(1) + 0.5 * ((lp == sc) & ~yy).sum(1)) / 9).mean(), -nested_nll(th, s, Lg_, wi, sel)[0] / sel.sum()

print('\n[C] nested logit by group, and same- vs other-group competitors (clicked events, 2 user halves; null = 1 multinomial draw/slate from the base MNL)')
for bn, Sb in base.items():
    S0 = (Sb - Sb.mean(1, keepdims=True)) / Sb.std()
    m_same = np.where(n_same > 0, (same * S0[:, None, :]).sum(2) / np.maximum(n_same, 1), 0)
    m_oth = ((~same) * S0[:, None, :]).sum(2) - S0; m_oth = m_oth / np.maximum(9 - n_same, 1)
    lse_same = np.log((same * np.exp(S0)[:, None, :]).sum(2) + 1e-3)
    Xb = S0[:, :, None]; Xc = np.stack([S0, n_same, m_same, lse_same], 2)
    for lab_, Wn in (('real', win), ) + tuple((f'null{r}', None) for r in range(3)):
        if Wn is None:
            bb = cl_fit(Xb, win, clk); z = Xb @ bb; pr = np.exp(z - z.max(1, keepdims=True)); pr /= pr.sum(1, keepdims=True)
            Wn = (rng.random(len(pr))[:, None] > np.cumsum(pr, 1)).sum(1)
        out = []
        for hA, hB in ((half & clk, ~half & clk), (~half & clk, half & clk)):
            b0 = cl_fit(Xb, Wn, hA); b1 = cl_fit(Xc, Wn, hA)
            l0, a0 = cl_eval(Xb, b0, Wn, hB); l1, a1 = cl_eval(Xc, b1, Wn, hB)
            th = fit_nested(S0, Lc0, Wn, hA); an, ln = nested_auc(th, S0, Lc0, Wn, hB)
            out.append((b1, a1 - a0, l1 - l0, np.exp(th[1]), an - a0, ln - l0))
        b1m = np.mean([o[0] for o in out], 0)
        print(f'  {bn:22s} {lab_:5s} comp-terms b[s,n_same,mean_same,lse_same] {np.round(b1m, 3)}  dAUCw {np.mean([o[1] for o in out]):+.5f}  dLL/ev {np.mean([o[2] for o in out]):+.5f}'
              f' | nested lambda {np.mean([o[3] for o in out]):.3f}  dAUCw {np.mean([o[4] for o in out]):+.5f}  dLL/ev {np.mean([o[5] for o in out]):+.5f}', flush=True)
        if lab_ == 'null1': break
    # group click share vs predicted share by group multiplicity (base MNL probabilities)
    bb = cl_fit(Xb, win, clk); z = Xb @ bb; pr = np.exp(z - z.max(1, keepdims=True)); pr /= pr.sum(1, keepdims=True)
    gsh = (same | np.eye(10, dtype=bool)[None]) ; pg_pred = np.einsum('bkj,bj->bk', gsh, pr); pg_obs = np.einsum('bkj,bj->bk', gsh, np.eye(10)[win])
    line = []
    for nn in range(0, 5):
        mm = clk[:, None] & (n_same == nn)
        line.append(f'n_same={nn}: obs/pred {pg_obs[mm].sum() / pg_pred[mm].sum():.3f} (rows {mm.sum()})')
    print(f'    group share calibration (slot-weighted): ' + ' | '.join(line), flush=True)
print(f'  [{time.time()-t0:.0f}s]')

print('\n[D] user x group affinity in choice beyond exposure (cond. logit on the Q11 bag score; same frame/null)')
Sb = base['Q11 bag (logit rank)']; S0 = (Sb - Sb.mean(1, keepdims=True)) / Sb.std(); Xb = S0[:, :, None]
bb = cl_fit(Xb, win, clk); z = Xb @ bb; pr = np.exp(z - z.max(1, keepdims=True)); pr /= pr.sum(1, keepdims=True)
Wnull = (rng.random(len(pr))[:, None] > np.cumsum(pr, 1)).sum(1)
for fn, F in (('l_imp', [l_imp]), ('l_clk', [l_clk]), ('l_rel', [l_rel]), ('l_imp+l_clk+l_rel+n_same', [l_imp, l_clk, l_rel, n_same])):
    Xf = np.concatenate([Xb] + [((f - f.mean()) / f.std())[:, :, None] for f in F], 2); res = {}
    for lab_, Wn in (('real', win), ('null', Wnull)):
        d = []
        for hA, hB in ((half & clk, ~half & clk), (~half & clk, half & clk)):
            b0 = cl_fit(Xb, Wn, hA); b1 = cl_fit(Xf, Wn, hA); d.append(cl_eval(Xf, b1, Wn, hB)[1] - cl_eval(Xb, b0, Wn, hB)[1])
        res[lab_] = (np.mean(d), b1)
    print(f'  {fn:28s} real dAUCw {res["real"][0]:+.5f} (b {np.round(res["real"][1][1:], 3)})  null {res["null"][0]:+.5f}', flush=True)

print('\n[E] has-click vs slate group composition (tsf20 sum p; cross-fitted ridge; null any ~ Bern(sum p))')
Pany = np.clip(P.sum(1), 1e-4, 1 - 1e-4); anyY = Y.any(1); anyS = rng.random(len(Pany)) < Pany
oh = np.zeros((len(U), K)); np.add.at(oh, (np.repeat(np.arange(len(U)), 10), Lc0.ravel()), 1)
pim = pi_imp[U[:, None], Lc0].sum(1); pcl = pi_clk[U[:, None], Lc0].sum(1)
Zs = {'20 group counts': oh, '+ pi match, distinct, max mult, sum l_clk': np.c_[oh, pim, pcl, (oh > 0).sum(1), oh.max(1), l_clk.sum(1)],
      '+ counts x user top-group flags': np.c_[oh, pim, pcl, (oh > 0).sum(1), oh.max(1), l_clk.sum(1), oh * (pi_imp[U] > 2 * pg)]}
for nm, Yl in (('real', anyY), ('null', anyS)):
    res = Yl - Pany
    for zn, Z in Zs.items():
        pr_ = np.zeros(len(U))
        for h in (half, ~half): pr_[~h] = Ridge(10.0).fit(Z[h], res[h]).predict(Z[~h])
        g = []
        for h in (half, ~half):
            lr = LogisticRegression(C=1.0).fit(np.c_[lg(Pany), pr_][h], Yl[h]); g.append(AUC(Yl[~h], lr.decision_function(np.c_[lg(Pany), pr_][~h])) - AUC(Yl[~h], Pany[~h]))
        print(f'  {nm} {zn:42s} corr {np.corrcoef(pr_, res)[0, 1]:+.4f}  has-click AUC gain {np.mean(g):+.5f}', flush=True)
# per-group P(any) effect: has-click residual by count of each group in the slate (slope per group, real)
res = anyY - Pany; sl = np.linalg.lstsq(np.c_[np.ones(len(U)), oh], res, rcond=None)[0][1:]
print(f'  per-group slope of has-click residual on group count (real): range {sl.min():+.4f}..{sl.max():+.4f} sd {sl.std():.4f}')

print('\n[F] val (day-4 first events) vs eval slates: group structure (all-train groups; eval items unseen in train = unlabelled)')
Ev = np.load('data/eval.npz'); o3 = np.argsort(Ev['r_ev'], kind='stable'); ecand = Ev['r_item'][o3].astype(np.int64).reshape(-1, 10)
eeu = Ev['e_user'].astype(np.int64); ets_e = Ev['e_ts']; Cend = T0 + 7 * DAY
ehev = np.repeat(np.arange(len(eeu)), np.diff(Ev['h_off'])); EHK = np.unique(ehev * NI + Ev['h_item'].astype(np.int64))
eFR = ~np.isin(np.arange(len(eeu))[:, None] * NI + ecand, EHK)
eL = np.where(ecand < NI, laba[np.minimum(ecand, NI - 1)], -1)
pi_all = np.bincount(np.repeat(eu, 10) * K + np.maximum(L, 0).ravel(), minlength=NU * K).reshape(NU, K).astype(float)
pi_v = np.bincount(Iu4 * K + np.maximum(laba[Ii4], 0), minlength=NU * K).reshape(NU, K).astype(float)   # pre-day-4
def fstats(Lm, Fm, uu, pi):
    tot = pi[uu].sum(1); okk = tot >= 20
    top = np.argmax(pi[uu], 1); r_ = np.argsort(np.argsort(-pi[uu], 1), 1)
    Fm = Fm & (Lm >= 0); rr = r_[np.arange(len(uu))[:, None], np.maximum(Lm, 0)]
    shr = (pi[uu] / np.maximum(tot, 1)[:, None])[np.arange(len(uu))[:, None], np.maximum(Lm, 0)]
    oh_ = np.zeros((len(uu), K)); rws = np.repeat(np.arange(len(uu)), 10)[Fm.ravel()]; np.add.at(oh_, (rws, Lm.ravel()[Fm.ravel()]), 1)
    n = oh_.sum(1); o_ = okk & (n >= 2)
    return (f'users {okk.sum():6d} fresh {Fm[okk].mean():.3f} unlabelled {(Lm[okk] < 0).mean():.3f} top1 {(rr[Fm & okk[:, None]] == 0).mean():.3f} top3 {(rr[Fm & okk[:, None]] < 3).mean():.3f} '
            f'mean pi(g) {shr[Fm & okk[:, None]].mean():.3f} P(same|pair) {((oh_ * (oh_ - 1)).sum(1)[o_] / (n * (n - 1))[o_]).mean():.4f}')
print('  val  (pi from pre-day-4 slates): ' + fstats(L[rv_ev], FR[rv_ev], U, pi_v))
dl = (ets_e - Cend) / 3600
for lo, hi in ((0, 24), (24, 72), (72, 200)):
    mm = (dl >= lo) & (dl < hi)
    print(f'  eval delay {lo:3d}-{hi:3d}h (pi from all train): ' + fstats(eL[mm], eFR[mm], eeu[mm], pi_all))
dlv = (ets[rv_ev] - C4) / 3600
for lo, hi in ((0, 24), (24, 72)):
    mm = (dlv >= lo) & (dlv < hi)
    print(f'  val  delay {lo:3d}-{hi:3d}h: ' + fstats(L[rv_ev][mm], FR[rv_ev][mm], U[mm], pi_v))
print(f'done [{time.time()-t0:.0f}s]')
