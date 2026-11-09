# magpie cycle 4: ORACLE-SUBSTITUTION study on the calibrated twin v3 (Adarsh r6_twin3, 20-group exposure sampler).
# Light production recipe (stated in docs/LOOP_magpie/CYCLE4_ORACLE.md):
#   components estimated from twin data with ts < C4 (deduped click cells, impressions of events < C4, the val event's own
#   history for the repeat flag): item taste V^ (FT k14 vectors built on the twin by build_ft.py), user taste U^ (vMF mean
#   direction of clicked V^ + skip direction), exposure (twin's own impression basis: 20 groups, Dirichlet group mix pi^_u,
#   exposure direction E^_u), no-click propensity c^_u (shrunk logit has-click rate), repeat bonus (MNL coefficient);
#   stage 1 = structural MNL with outside option (per-slot utility linear in the component features, outside utility
#   linear in the c_u features), stage 2 = shallow LightGBM residual head (init = stage-1 logit) on the same block;
#   both cross-fitted with 4 event folds on the val events (first event per user in [C4, C4 + 1 day)).
# Each arm replaces ONE estimated component by its TRUE twin value inside the same recipe (coefficients still fitted).
# Run from the magpie root: python -P tools/loop/mg_c4_oracle.py   (env ARMS=comma list to restrict; SEEDS=n head seeds)
import os, sys, json, time, numpy as np, scipy.sparse as sp
from scipy.optimize import minimize
from sklearn.metrics import roc_auc_score
import lightgbm as lgb
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from mg_c4_twin3_common import T0, DAY, C4, NU, NI, K, F32, unit, basis, user_sum, group_means, first_events, rep_flags

D = 'work_c4/twin3'; t0 = time.time()
def log(*a): print(f'[{time.time() - t0:5.0f}s]', *a, flush=True)
T = np.load(f'{D}/train.npz'); Z = np.load(f'{D}/twin.npz'); TR = np.load(f'{D}/truth.npz')
PAR = json.loads(str(TR['params'])); log('true params', {k: round(v, 3) for k, v in PAR.items()})
eu = T['e_user'].astype(np.int64); ets = T['e_ts']; nE = len(eu)
C = T['r_item'].reshape(-1, 10).astype(np.int64); Y = T['r_click'].reshape(-1, 10).astype(bool)
hoff = T['h_off']; hitem = T['h_item']; hts = T['h_ts']
REP = Z['rep']; P_true = Z['p']
assert (C == Z['C']).all()

# ---------------------------------------------------------------- leak-free inputs (< C4)
VE = first_events(eu, ets, C4, C4 + DAY); nv = len(VE); log(f'val events {nv:,} (rows {10 * nv:,}); has-click {Y[VE].any(1).mean():.4f}')
pre = np.flatnonzero(ets < C4)
hu = np.repeat(eu, np.diff(hoff)); okh = hts < C4
cu_ = np.r_[hu[okh], np.repeat(eu[pre], 10)[Y[pre].ravel()]]; ci_ = np.r_[hitem[okh], C[pre][Y[pre]]]
key = np.unique(cu_ * NI + ci_); Lu, Li = key // NI, key % NI; del cu_, ci_, key, hu
log(f'click cells < C4: {len(Lu):,}')
sk = ~Y[pre]; Su = np.repeat(eu[pre], 10)[sk.ravel()]; Si = C[pre][sk]                 # skipped impressions < C4
Iu = np.repeat(eu[pre], 10); Ii = C[pre].ravel()                                        # all impressions < C4
n_ev = np.bincount(eu[pre], minlength=NU).astype(float); n_hc = np.bincount(eu[pre], weights=Y[pre].any(1), minlength=NU)
n_clk = np.bincount(Lu, minlength=NU).astype(float)

vu = np.repeat(eu[VE], 10); vi = C[VE].ravel(); vy = Y[VE].ravel().astype(np.int8); vrep = REP[VE].ravel().astype(F32)
vL = np.repeat(np.diff(hoff)[VE], 10).astype(F32)
fold = (np.arange(nv) * 2654435761 % 2**32 % 4)                                         # event folds (hash of position)

# ---------------------------------------------------------------- estimators
def taste_feats(Vi, Uu=None):
    """per-row taste block from item vectors Vi (unit rows): s = U.V (U = vMF mean dir of clicked Vi, or given), r = mean
    resultant length, skip direction score, n-shrunk score."""
    Vi = unit(Vi).astype(F32)
    if Uu is None:
        Q = user_sum(Lu, Li, Vi); r = np.linalg.norm(Q, axis=1) / np.maximum(n_clk, 1); Uu = unit(Q).astype(F32)
        Qs = unit(user_sum(Su, Si, Vi)).astype(F32)
        s = np.einsum('nd,nd->n', Uu[vu], Vi[vi]); ss = np.einsum('nd,nd->n', Qs[vu], Vi[vi])
        w = (n_clk / (n_clk + 5))[vu]
        return dict(t_s=s, t_sw=s * w, t_skip=ss, t_r=r[vu].astype(F32))
    s = np.einsum('nd,nd->n', Uu[vu], Vi[vi])
    return dict(t_s=s)

EST_G = {}
def expo_est():
    G, lab, ni = basis(Iu, Ii)
    lab0 = np.maximum(lab, 0); nug = np.bincount(Iu * K + lab0[Ii], minlength=NU * K).reshape(NU, K).astype(float)
    pg = nug.sum(0) / nug.sum(); a0 = 32.0
    LP = np.log(((a0 * pg + nug) / (a0 + nug.sum(1, keepdims=True))) / pg).astype(F32)
    m = group_means(G, lab, ni.astype(float)); Eh = unit(user_sum(Iu, Ii, G)).astype(F32); EST_G.update(G=G, Eh=Eh)
    g = lab0[vi]
    return dict(x_lpi=LP[vu, g], x_win=np.einsum('nd,nd->n', Eh[vu], G[vi] - m[g]), x_ef=np.einsum('nd,nd->n', Eh[vu], G[vi]))

def expo_true():
    G, lab, mg, E, LPI = TR['G'], np.maximum(TR['lab'], 0), TR['mg'], TR['E'], TR['LPI']
    g = lab[vi]
    return dict(x_lpi=LPI[vu, g], x_win=np.einsum('nd,nd->n', E[vu], G[vi] - mg[g]), x_ef=np.einsum('nd,nd->n', E[vu], G[vi]))

rate = (n_hc + 5 * n_hc.sum() / n_ev.sum()) / (n_ev + 5)
CU_EST = dict(c_hat=np.log(rate / (1 - rate))[vu].astype(F32), c_n=np.log1p(n_ev)[vu].astype(F32))
CU_TRUE = dict(c_hat=(PAR['c0'] + PAR['sigma'] * TR['ZU'])[vu].astype(F32), c_n=np.log1p(n_ev)[vu].astype(F32))

ft = np.load(f'{D}/ft_c{C4}_k14_r0.4_c0.35_e8.npz')['V']; Vhat = unit(ft).astype(F32)
Vt, Ut = TR['V'], TR['U']
seen = np.bincount(Li, minlength=NI) > 0
A = np.linalg.lstsq(Vhat[seen], Vt[seen], rcond=None)[0]; Vhat8 = unit(Vhat @ A).astype(F32)   # gauge alignment only
log(f'cos(V^, V) after 14->8 alignment: {(Vhat8 * Vt).sum(1)[seen].mean():.4f} (items with clicks)')
Q = unit(user_sum(Lu, Li, Vhat8)); hasc = n_clk > 0
log(f'cos(U^ from V^8, U): {(Q * Ut).sum(1)[hasc].mean():.4f} (users with clicks); from true V: '
    f'{(unit(user_sum(Lu, Li, Vt)) * Ut).sum(1)[hasc].mean():.4f}')

TASTE_EST = taste_feats(Vhat); log('taste est done')
EXPO_EST = expo_est(); log('exposure basis est done')
EXPO_TRUE = expo_true()

# ---------------------------------------------------------------- recipe
def mnl_fit(Xs, Xo, tr, fix=None):
    """Xs: (n,10,p) slot features, Xo: (n,q) outside features (const added). Max likelihood of the MNL with outside
    option on events tr. fix: {slot feature index: value}."""
    p, q = Xs.shape[2], Xo.shape[1] + 1
    Xo1 = np.c_[np.ones(len(Xo)), Xo]; yy = Y[VE][tr]; Xs_, Xo_ = Xs[tr], Xo1[tr]; free = [j for j in range(p) if not fix or j not in fix]
    def f(th):
        b = np.zeros(p); b[free] = th[:len(free)]
        if fix: b[list(fix)] = list(fix.values())
        c = th[len(free):]
        z = Xs_ @ b; zo = Xo_ @ c; mx = np.maximum(z.max(1), zo)
        ez = np.exp(z - mx[:, None]); eo = np.exp(zo - mx); den = ez.sum(1) + eo
        pr = ez / den[:, None]; po = eo / den
        ll = (z * yy).sum() + (zo * ~yy.any(1)).sum() - (mx + np.log(den)).sum()
        gz = yy - pr; go = (~yy.any(1)) - po
        g = np.r_[np.einsum('nk,nkp->p', gz, Xs_)[free], Xo_.T @ go]
        return -ll / len(tr), -g / len(tr)
    th = minimize(f, np.zeros(len(free) + q), jac=True, method='L-BFGS-B').x
    b = np.zeros(p); b[free] = th[:len(free)]
    if fix: b[list(fix)] = list(fix.values())
    return b, th[len(free):]

def mnl_pred(Xs, Xo, b, c):
    z = Xs @ b; zo = np.c_[np.ones(len(Xo)), Xo] @ c; mx = np.maximum(z.max(1), zo)
    ez = np.exp(z - mx[:, None]); return ez / (ez.sum(1) + np.exp(zo - mx))[:, None]

def wauc(sc):
    S = sc.reshape(-1, 10); Yv = Y[VE]; ok = Yv.sum(1) == 1; s, yv = S[ok], Yv[ok]
    sp_ = s[yv][:, None]; neg = ~yv
    return float(((((s < sp_) & neg).sum(1) + 0.5 * ((s == sp_) & neg).sum(1)) / neg.sum(1)).mean())

SEEDS = int(os.environ.get('SEEDS', 2))
def run(name, taste, expo, cu, fix_gamma=False):
    slot = {**taste, **expo, 'rep': vrep}; sk_ = list(slot)
    Xs = np.stack([slot[k] for k in sk_], 1).reshape(nv, 10, -1).astype(np.float64)
    Xo = np.stack([cu['c_hat'][::10], cu['c_n'][::10]], 1).astype(np.float64)
    fix = {sk_.index('rep'): PAR['gamma']} if fix_gamma else None
    P1 = np.zeros((nv, 10)); coefs = []
    for f in range(4):
        b, c = mnl_fit(Xs, Xo, fold != f, fix); P1[fold == f] = mnl_pred(Xs[fold == f], Xo[fold == f], b, c); coefs.append(b)
    p1 = np.clip(P1.ravel(), 1e-6, 1 - 1e-6); z1 = np.log(p1 / (1 - p1))
    feats = np.column_stack([slot[k] for k in sk_] + [cu['c_hat'], cu['c_n'], vL, np.log1p(n_clk)[vu], z1]).astype(F32)
    rf = np.repeat(fold, 10); p2 = np.zeros(len(vy))
    for sd in range(SEEDS):
        for f in range(4):
            tr, te = rf != f, rf == f
            m = lgb.train(dict(objective='binary', learning_rate=0.03, num_leaves=7, min_data_in_leaf=500, lambda_l2=10,
                               feature_fraction=0.9, bagging_fraction=0.8, bagging_freq=1, seed=sd, verbose=-1, num_threads=8),
                          lgb.Dataset(feats[tr], vy[tr], init_score=z1[tr]), 300)
            p2[te] += 1 / (1 + np.exp(-(z1[te] + m.predict(feats[te], raw_score=True)))) / SEEDS
    r = dict(arm=name, mnl_g=roc_auc_score(vy, p1), mnl_w=wauc(p1), g=roc_auc_score(vy, p2), w=wauc(p2),
             coef={k: round(float(np.mean([cc[j] for cc in coefs])), 3) for j, k in enumerate(sk_)})
    log(f"{name:14s} MNL global {r['mnl_g']:.5f} within {r['mnl_w']:.5f} | +GBDT global {r['g']:.5f} within {r['w']:.5f} | {r['coef']}")
    return r

# ---------------------------------------------------------------- truth-free candidate builds (tested on the twin)
n_item = np.bincount(Li, minlength=NI).astype(float)
def cos_true(Vx):    # diagnostic only: cos to true V after a 14->8 linear gauge map
    A_ = np.linalg.lstsq(Vx[seen], Vt[seen], rcond=None)[0]; return float((unit(Vx @ A_) * Vt).sum(1)[seen].mean())
def item_prior(lam):
    """B1: shrink each FT item vector toward its exposure-basis prediction G_i M (M = click-weighted LS of V^ on G^)."""
    G = EST_G['G']; w = np.sqrt(n_item[seen])[:, None]
    M = np.linalg.lstsq(G[seen] * w, Vhat[seen] * w, rcond=None)[0]; Pr = unit(G @ M)
    a = (n_item / (n_item + lam))[:, None]; Vs = unit(a * Vhat + (1 - a) * Pr).astype(F32)
    log(f'B1 lam {lam}: R2-ish cos(V^, prior) {(Vhat * Pr).sum(1)[seen].mean():.3f}; cos to truth {cos_true(Vs):.4f} (V^ {cos_true(Vhat):.4f})')
    return Vs
def pca_trunc(k):
    """B1b: keep the top-k principal directions of the (click-weighted) FT vectors (truth-free subspace guess)."""
    w = np.sqrt(n_item[seen])[:, None]; _, s, Wt = np.linalg.svd(Vhat[seen] * w, full_matrices=False)
    Vk = unit(Vhat @ Wt[:k].T).astype(F32); log(f'B1b pca k={k}: sv {np.round(s / s[0], 2)}; cos to truth {cos_true(Vk):.4f}')
    return Vk
def user_prior(lam):
    """B2: add an exposure-predicted taste direction to the user's click sum: Q_u + lam * unit(E^_u M_u)."""
    Eh = EST_G['Eh']; Q = user_sum(Lu, Li, Vhat); Uh = unit(Q); h = n_clk > 0
    M = np.linalg.lstsq(Eh[h], Uh[h], rcond=None)[0]; Pr = unit(Eh @ M)
    Us = unit(Q + lam * Pr).astype(F32)
    Ut8 = unit(Uh @ np.linalg.lstsq(Vhat[seen], Vt[seen], rcond=None)[0]); Us8 = unit(Us @ np.linalg.lstsq(Vhat[seen], Vt[seen], rcond=None)[0])
    log(f'B2 lam {lam}: cos(U^, prior) {(Uh * Pr).sum(1)[h].mean():.3f}; cos to true U {(Us8 * Ut).sum(1)[h].mean():.4f} (plain {(Ut8 * Ut).sum(1)[h].mean():.4f}); '
        f'users with 0 clicks: {(~h).mean():.3f} -> prior cos {(unit(Pr @ np.linalg.lstsq(Vhat[seen], Vt[seen], rcond=None)[0]) * Ut).sum(1)[~h].mean():.3f}')
    return {**TASTE_EST, 't_s': np.einsum('nd,nd->n', Us[vu], Vhat[vi]), 't_sw': np.einsum('nd,nd->n', Us[vu], Vhat[vi]) * (n_clk / (n_clk + 5))[vu]}

def ft_k(k, trunc=None):
    """FT vectors fitted at K_SVD=k on the twin; optional top-`trunc` principal truncation (B1b on that K)."""
    Vk = unit(np.load(f'{D}/ft_c{C4}_k{k}_r0.4_c0.35_e8.npz')['V']).astype(F32)
    if trunc:
        w = np.sqrt(n_item[seen])[:, None]; _, s, Wt = np.linalg.svd(Vk[seen] * w, full_matrices=False)
        log(f'K{k} sv {np.round(s / s[0], 2)}'); Vk = unit(Vk @ Wt[:trunc].T).astype(F32)
    log(f'K{k} trunc {trunc}: cos to truth {cos_true(Vk):.4f}'); return Vk

def perdim(Vk):
    """B3: taste split per principal direction: features U_k V_k in the click-weighted PCA basis of the FT vectors, so
    the MNL/head learns a per-dimension weight (spectral shrinkage) instead of a fixed K."""
    w = np.sqrt(n_item[seen])[:, None]; _, s, Wt = np.linalg.svd(Vk[seen] * w, full_matrices=False)
    Vr = (Vk @ Wt.T).astype(F32); Uh = unit(user_sum(Lu, Li, Vk)) @ Wt.T
    out = {**taste_feats(Vk)}; out.pop('t_s')
    for j in range(Vr.shape[1]): out[f'd{j}'] = (Uh[vu, j] * Vr[vi, j]).astype(F32)
    return out

def user_map(Vk, beta=None, kappa0=2.0, steps=60, lr=0.5):
    """B4: user taste by choice-likelihood MAP on the sphere: clicked events < C4 (10-way conditional logit, the clicked
    slot vs its 9 skipped slot-mates, beta fitted by a 1-D search) + the vMF prior toward the Rocchio direction with
    concentration kappa0. Projected gradient ascent, all users at once."""
    ce = pre[Y[pre].any(1)]; cu_e = eu[ce]; Cc = C[ce]; kc = Y[ce].argmax(1)
    U0 = unit(user_sum(Lu, Li, Vk)).astype(np.float64); Vd = Vk.astype(np.float64)
    def fit(b):
        U = U0.copy()
        for _ in range(steps):
            z = b * np.einsum('nd,nkd->nk', U[cu_e], Vd[Cc]); z -= z.max(1, keepdims=True); p = np.exp(z); p /= p.sum(1, keepdims=True)
            g_e = b * (Vd[Cc[np.arange(len(ce)), kc]] - np.einsum('nk,nkd->nd', p, Vd[Cc]))
            Gr = np.zeros_like(U); np.add.at(Gr, cu_e, g_e); Gr += kappa0 * U0
            cnt = np.bincount(cu_e, minlength=NU)[:, None] + kappa0
            U = unit(U + lr * Gr / cnt)
        ll = (np.log(p[np.arange(len(ce)), kc] + 1e-12)).mean(); return U, ll
    if beta is None:
        best = None
        for b in (3.0, 5.0, 8.0):
            U, ll = fit(b); log(f'  B4 beta {b}: train ll {ll:.4f}')
            if best is None or ll > best[1]: best = (U, ll, b)
        U, beta = best[0], best[2]
    else:
        U, _ = fit(beta)
    U = U.astype(F32); h = n_clk > 0
    A_ = np.linalg.lstsq(Vk[seen], Vt[seen], rcond=None)[0]
    log(f'B4 beta {beta}: cos to true U {(unit(U @ A_) * Ut).sum(1)[h].mean():.4f} (Rocchio {(unit(U0 @ A_) * Ut).sum(1)[h].mean():.4f})')
    out = taste_feats(Vk); s = np.einsum('nd,nd->n', U[vu], Vk[vi]).astype(F32)
    out['t_map'] = s; out['t_mapw'] = s * (n_clk / (n_clk + 5))[vu].astype(F32)
    return out

def expo_truebasis_estmix():
    """c3: TRUE item basis/groups (G, lab, m_g), user mix pi^_u and E^_u ESTIMATED from twin impressions < C4."""
    G, lab, mg = TR['G'], np.maximum(TR['lab'], 0), TR['mg']
    nug = np.bincount(Iu * K + lab[Ii], minlength=NU * K).reshape(NU, K).astype(float); pg = nug.sum(0) / nug.sum(); a0 = 32.0
    LP = np.log(((a0 * pg + nug) / (a0 + nug.sum(1, keepdims=True))) / pg).astype(F32); Eh = unit(user_sum(Iu, Ii, G)).astype(F32)
    g = lab[vi]; log(f'c3: cos(E^, E) {(Eh * TR["E"]).sum(1).mean():.4f}; corr(LPI^, LPI) {np.corrcoef(LP.ravel(), TR["LPI"].ravel())[0, 1]:.4f}')
    return dict(x_lpi=LP[vu, g], x_win=np.einsum('nd,nd->n', Eh[vu], G[vi] - mg[g]), x_ef=np.einsum('nd,nd->n', Eh[vu], G[vi]))

def expo_est_window(hi, first_only=False):
    """B5: the estimated exposure block (twin's own basis, mix, E^) from ALL label-free impressions of events < hi
    (hi = C4 + DAY: pre-cutoff impressions + every slate of the target window, the val analog of train + eval slates)."""
    global Iu, Ii
    keep = (Iu, Ii); ew = np.flatnonzero(ets < hi) if not first_only else np.r_[pre, VE]   # first_only: production analog (own window first-event slates)
    Iu, Ii = np.repeat(eu[ew], 10), C[ew].ravel()
    try:
        out = expo_est(); log(f"B5 window < C4+{(hi - C4) / DAY:g}d: {len(ew):,} events of impressions")
        return out
    finally:
        Iu, Ii = keep

ARMS = {
    'B5_first':  lambda: run('B5 expo, impr <C4 + window first slates (production analog)', TASTE_EST, expo_est_window(C4 + DAY, True), CU_EST),
    'B5_1d':     lambda: run('B5 expo, impr < C4+1d', TASTE_EST, expo_est_window(C4 + DAY), CU_EST),
    'B5_3d':     lambda: run('B5 expo, impr < C4+3d', TASTE_EST, expo_est_window(C4 + 3 * DAY), CU_EST),
    'c1_lpi':    lambda: run('c1: true LPI only', TASTE_EST, {**EXPO_EST, 'x_lpi': EXPO_TRUE['x_lpi']}, CU_EST),
    'c2_E':      lambda: run('c2: true E-terms only', TASTE_EST, {**EXPO_EST, 'x_win': EXPO_TRUE['x_win'], 'x_ef': EXPO_TRUE['x_ef']}, CU_EST),
    'c3_basis':  lambda: run('c3: true basis, est mix', TASTE_EST, expo_truebasis_estmix(), CU_EST),
    'B4_9':      lambda: run('B4 MAP-U, K14 pca9', user_map(pca_trunc(9)), EXPO_EST, CU_EST),
    'B4_14':     lambda: run('B4 MAP-U, K14', user_map(Vhat), EXPO_EST, CU_EST),
    'B4_true':   lambda: run('B4 MAP-U, true V', user_map(Vt), EXPO_EST, CU_EST),
    'B3_14':     lambda: run('B3 per-dim K14', perdim(Vhat), EXPO_EST, CU_EST),
    'B3_24':     lambda: run('B3 per-dim K24', perdim(ft_k(24)), EXPO_EST, CU_EST),
    'K9':        lambda: run('FT K9', taste_feats(ft_k(9)), EXPO_EST, CU_EST),
    'K10':       lambda: run('FT K10', taste_feats(ft_k(10)), EXPO_EST, CU_EST),
    'K24':       lambda: run('FT K24', taste_feats(ft_k(24)), EXPO_EST, CU_EST),
    'K24t10':    lambda: run('FT K24 -> pca10', taste_feats(ft_k(24, 10)), EXPO_EST, CU_EST),
    'K14t9':     lambda: run('FT K14 -> pca9', taste_feats(pca_trunc(9)), EXPO_EST, CU_EST),
    'K14t11':    lambda: run('FT K14 -> pca11', taste_feats(pca_trunc(11)), EXPO_EST, CU_EST),
    'B1_10':     lambda: run('B1 item prior 10', taste_feats(item_prior(10)), EXPO_EST, CU_EST),
    'B1_40':     lambda: run('B1 item prior 40', taste_feats(item_prior(40)), EXPO_EST, CU_EST),
    'B1b_8':     lambda: run('B1b pca 8', taste_feats(pca_trunc(8)), EXPO_EST, CU_EST),
    'B1b_10':    lambda: run('B1b pca 10', taste_feats(pca_trunc(10)), EXPO_EST, CU_EST),
    'B2_1':      lambda: run('B2 user prior 1', user_prior(1.0), EXPO_EST, CU_EST),
    'B2_3':      lambda: run('B2 user prior 3', user_prior(3.0), EXPO_EST, CU_EST),
    'baseline':  lambda: run('baseline', TASTE_EST, EXPO_EST, CU_EST),
    'gauge8':    lambda: run('gauge8 (V^8)', taste_feats(Vhat8), EXPO_EST, CU_EST),
    'a_V':       lambda: run('a: true V', taste_feats(Vt), EXPO_EST, CU_EST),
    'b_U':       lambda: run('b: true U', taste_feats(Vhat8, Ut), EXPO_EST, CU_EST),
    'c_expo':    lambda: run('c: true expo', TASTE_EST, EXPO_TRUE, CU_EST),
    'd_cu':      lambda: run('d: true c_u', TASTE_EST, EXPO_EST, CU_TRUE),
    'e_gamma':   lambda: run('e: true gamma', TASTE_EST, EXPO_EST, CU_EST, fix_gamma=True),
    'ab':        lambda: run('a+b: true U,V', taste_feats(Vt, Ut), EXPO_EST, CU_EST),
    'all':       lambda: run('all true', taste_feats(Vt, Ut), EXPO_TRUE, CU_TRUE, fix_gamma=True),
}
sel = os.environ.get('ARMS', ','.join(ARMS)).split(',')
pt = P_true[VE].ravel()
log(f'TRUE-p ceiling: global {roc_auc_score(vy, pt):.5f} within {wauc(pt):.5f}')
def _varm(a):   # cycle 5: ARMS=V=<path.npy> scores any item-vector file through the same recipe
    pth = a[2:]; return run(os.path.basename(pth)[:-4], taste_feats(unit(np.load(pth).astype(np.float64)).astype(F32)), EXPO_EST, CU_EST)
def _warm(a):   # W=<p1>|<p2>: taste blocks of both vector files side by side (feature union, no averaging)
    p1, p2 = a[2:].split('|'); t1 = taste_feats(unit(np.load(p1).astype(np.float64)).astype(F32)); t2 = taste_feats(unit(np.load(p2).astype(np.float64)).astype(F32))
    return run('W:' + os.path.basename(p1)[:-4] + '+' + os.path.basename(p2)[:-4], {**t1, **{k + '_2': v for k, v in t2.items()}}, EXPO_EST, CU_EST)
def _sarm(a):   # R16: S=<glob> mean over files of each taste column (posterior-predictive score average)
    import glob as _g
    fs = sorted(_g.glob(a[2:])); T_ = [taste_feats(unit(np.load(f).astype(np.float64)).astype(F32)) for f in fs]
    return run(f'S:{len(fs)} files', {k: np.mean([t[k] for t in T_], 0).astype(F32) for k in T_[0]}, EXPO_EST, CU_EST)
def _parm(a):   # R23: P=<npz> posterior-predictive mean taste term over samples (single taste column t_s)
    z = np.load(a[2:]); Us, Vs = z['U'], z['V']
    ts = np.mean([np.einsum('nd,nd->n', Us[k][vu].astype(np.float32), Vs[k][vi].astype(np.float32)) for k in range(len(Us))], 0).astype(F32)
    return run(f'P:{len(Us)} posterior samples', {'t_s': ts}, EXPO_EST, CU_EST)
def _qarm(a):   # matched control: single t_s column from a vector file with Rocchio users
    Vq = unit(np.load(a[2:]).astype(np.float64)).astype(F32); Uq = unit(user_sum(Lu, Li, Vq)).astype(F32)
    return run('Q:' + os.path.basename(a[2:])[:-4] + ' t_s only', taste_feats(Vq, Uq), EXPO_EST, CU_EST)
def _rarm(a):   # R46: R=<vecfile>|<samples npz>: full point taste block of the vector file + the PP mean t_s column
    pv, ps = a[2:].split('|'); z = np.load(ps); Us, Vs = z['U'], z['V']
    ts = np.mean([np.einsum('nd,nd->n', Us[k][vu].astype(np.float32), Vs[k][vi].astype(np.float32)) for k in range(len(Us))], 0).astype(F32)
    return run('R:' + os.path.basename(pv)[:-4] + ' + PP', {**taste_feats(unit(np.load(pv).astype(np.float64)).astype(F32)), 'pp_ts': ts}, EXPO_EST, CU_EST)
res = [_rarm(a) if a.startswith('R=') else _varm(a) if a.startswith('V=') else _warm(a) if a.startswith('W=') else _sarm(a) if a.startswith('S=') else _parm(a) if a.startswith('P=') else _qarm(a) if a.startswith('Q=') else ARMS[a]() for a in sel]
b0 = res[0]
print('\narm, MNL global, MNL within, GBDT global, GBDT within, gain global, gain within (vs first arm)')
for r in res:
    print(f"{r['arm']:16s} {r['mnl_g']:.5f} {r['mnl_w']:.5f} {r['g']:.5f} {r['w']:.5f} {r['g'] - b0['g']:+.5f} {r['w'] - b0['w']:+.5f}")
json.dump(dict(ceiling=dict(g=roc_auc_score(vy, pt), w=wauc(pt)), res=res), open(f'{D}/oracle.json', 'w'), indent=1, default=float)
