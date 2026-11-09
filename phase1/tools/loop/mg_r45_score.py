# R45 (a): REAL-data light-recipe scoring of posterior-predictive (PP) taste columns vs point taste columns.
# Rows = first event per user in [CUT, CUT + 1 day) (day-4 val with the default CUT). Inputs < CUT only. Recipe = the twin
# oracle's light recipe on real data: taste block + estimated exposure block (impression basis < CUT) + c_u features ->
# structural 11-way MNL (stage 1) -> shallow LightGBM residual head (stage 2), cross-fitted on 4 event folds.
# Taste blocks:
#   POINT (VPOINT file, 8-D): t_s = U.V (Rocchio U over clicks < CUT), t_sw = t_s * n/(n+5), t_skip (skip-direction score), t_r
#   PP (SAMPLES npz from mg_r45_langevin_real.py): pp_ts = mean_s u_s.v_s, pp_lme = log mean_s exp(b u_s.v_s) / b,
#       pp_sh = mean_s within-slate softmax share of b u_s.v_s, pp_sd = sd_s of u_s.v_s   (b = the chain's fitted beta)
#   PMEAN: the samples' mean directions (mU, mV) as a point block
#   CUT=1737676800 VPOINT=<r25 c4 npy> SAMPLES=<r45 npz> python tools/loop/mg_r45_score.py
import os, sys, time, numpy as np
from scipy.optimize import minimize
from sklearn.metrics import roc_auc_score
import lightgbm as lgb
sys.path.insert(0, 'tools/loop')
from mg_c4_twin3_common import C4, DAY, NU, NI, K, F32, unit, basis, user_sum, group_means, first_events, rep_flags
t0 = time.time()
def log(*a): print(f'[{time.time() - t0:5.0f}s]', *a, flush=True)
CUT = int(os.environ.get('CUT', C4)); D_ = os.environ.get('DATA_DIR', 'data'); T = np.load(f'{D_}/train.npz')
o = np.argsort(T['r_ev'], kind='stable'); C = T['r_item'][o].reshape(-1, 10).astype(np.int64); Y = T['r_click'][o].reshape(-1, 10).astype(bool)
eu = T['e_user'].astype(np.int64); ets = T['e_ts']; hoff = T['h_off']; hitem = T['h_item'].astype(np.int64); hts = T['h_ts']
REP, _ = rep_flags(C, hoff, hitem)
VE = first_events(eu, ets, CUT, CUT + DAY); nv = len(VE)
pre = np.flatnonzero(ets < CUT); hu = np.repeat(eu, np.diff(hoff)); okh = hts < CUT
key = np.unique(np.r_[hu[okh] * NI + hitem[okh], np.repeat(eu[pre], 10)[Y[pre].ravel()] * NI + C[pre][Y[pre]]]); Lu, Li = key // NI, key % NI
sk = ~Y[pre]; Su = np.repeat(eu[pre], 10)[sk.ravel()]; Si = C[pre][sk]; Iu = np.repeat(eu[pre], 10); Ii = C[pre].ravel()
n_ev = np.bincount(eu[pre], minlength=NU).astype(float); n_hc = np.bincount(eu[pre], weights=Y[pre].any(1), minlength=NU)
n_clk = np.bincount(Lu, minlength=NU).astype(float)
vu = np.repeat(eu[VE], 10); vi = C[VE].ravel(); vy = Y[VE].ravel().astype(np.int8); vrep = REP[VE].ravel().astype(F32)
vL = np.repeat(np.diff(hoff)[VE], 10).astype(F32); fold = (np.arange(nv) * 2654435761 % 2**32 % 4)
log(f'CUT {CUT}: val events {nv:,} (has-click {Y[VE].any(1).mean():.4f}); click cells {len(Lu):,}')

def point_feats(V, tag):
    V = unit(V.astype(np.float64)).astype(F32); Q = user_sum(Lu, Li, V); r = np.linalg.norm(Q, axis=1) / np.maximum(n_clk, 1)
    Uu = unit(Q).astype(F32); Qs = unit(user_sum(Su, Si, V)).astype(F32)
    s = np.einsum('nd,nd->n', Uu[vu], V[vi]); w = (n_clk / (n_clk + 5))[vu]
    return {f'{tag}_s': s, f'{tag}_sw': (s * w).astype(F32), f'{tag}_skip': np.einsum('nd,nd->n', Qs[vu], V[vi]), f'{tag}_r': r[vu].astype(F32)}

def pp_feats(path):
    z = np.load(path); Us, Vs = z['U'], z['V']; b = float(z['params'][0]); S = len(Us)
    acc = np.zeros(len(vu)); acc2 = np.zeros(len(vu)); lme = np.zeros(len(vu)); sh = np.zeros(len(vu)); mx = None
    E_ = np.zeros((S, len(vu)), np.float32)
    for k in range(S):
        t = np.einsum('nd,nd->n', Us[k][vu].astype(np.float32), Vs[k][vi].astype(np.float32)); E_[k] = t
        acc += t; acc2 += t * t
        e = np.exp(b * (t.reshape(-1, 10) - t.reshape(-1, 10).max(1, keepdims=True))); sh += (e / e.sum(1, keepdims=True)).ravel()
    m_ = (b * E_).max(0); lme = (m_ + np.log(np.exp(b * E_ - m_).mean(0))) / b
    mean = acc / S; sd = np.sqrt(np.maximum(acc2 / S - mean ** 2, 0))
    log(f'PP: {S} samples, beta {b:.3f}; corr(pp_ts, pp_lme) {np.corrcoef(mean, lme)[0, 1]:.4f}')
    out = {'pp_ts': mean.astype(F32), 'pp_lme': lme.astype(F32), 'pp_sh': (sh / S).astype(F32), 'pp_sd': sd.astype(F32)}
    if os.environ.get('PPX'):   # R47: uncertainty summaries of the per-sample slate softmax (sweep idea 1, BALD-style)
        Z = (b * E_).reshape(S, -1, 10); Z = Z - Z.max(2, keepdims=True); P = np.exp(Z); P /= P.sum(2, keepdims=True)   # S x nv x 10
        Pm = P.mean(0); H_m = -(Pm * np.log(Pm + 1e-12)).sum(1); H_s = -(P * np.log(P + 1e-12)).sum(2).mean(0)
        rk = (-Z).argsort(2).argsort(2).astype(F32)   # 0 = top of its slate
        top = (rk == 0).mean(0)
        out.update(ppx_q10=np.quantile(P, 0.1, axis=0).ravel().astype(F32), ppx_q90=np.quantile(P, 0.9, axis=0).ravel().astype(F32),
                   ppx_top=top.ravel().astype(F32), ppx_rk=rk.mean(0).ravel().astype(F32),
                   ppx_bald=np.repeat(H_m - H_s, 10).astype(F32), ppx_hm=np.repeat(H_m, 10).astype(F32))
        log(f'PPX: BALD MI mean {float((H_m - H_s).mean()):.4f}, top-share mean {float(top.mean()):.4f}')
    return out, z

def expo_est():
    G, lab, ni = basis(Iu, Ii); lab0 = np.maximum(lab, 0)
    nug = np.bincount(Iu * K + lab0[Ii], minlength=NU * K).reshape(NU, K).astype(float); pg = nug.sum(0) / nug.sum(); a0 = 32.0
    LP = np.log(((a0 * pg + nug) / (a0 + nug.sum(1, keepdims=True))) / pg).astype(F32)
    m = group_means(G, lab, ni.astype(float)); Eh = unit(user_sum(Iu, Ii, G)).astype(F32); g = lab0[vi]
    return dict(x_lpi=LP[vu, g], x_win=np.einsum('nd,nd->n', Eh[vu], G[vi] - m[g]), x_ef=np.einsum('nd,nd->n', Eh[vu], G[vi]))
rate = (n_hc + 5 * n_hc.sum() / n_ev.sum()) / (n_ev + 5)
CU = dict(c_hat=np.log(rate / (1 - rate))[vu].astype(F32), c_n=np.log1p(n_ev)[vu].astype(F32))

def mnl_fit(Xs, Xo, tr):
    p, q = Xs.shape[2], Xo.shape[1] + 1; Xo1 = np.c_[np.ones(len(Xo)), Xo]; yy = Y[VE][tr]; Xs_, Xo_ = Xs[tr], Xo1[tr]
    def f(th):
        b, c = th[:p], th[p:]; z = Xs_ @ b; zo = Xo_ @ c; mx = np.maximum(z.max(1), zo)
        ez = np.exp(z - mx[:, None]); eo = np.exp(zo - mx); den = ez.sum(1) + eo; pr = ez / den[:, None]; po = eo / den
        ll = (z * yy).sum() + (zo * ~yy.any(1)).sum() - (mx + np.log(den)).sum()
        return -ll / len(tr), -np.r_[np.einsum('nk,nkp->p', yy - pr, Xs_), Xo_.T @ ((~yy.any(1)) - po)] / len(tr)
    th = minimize(f, np.zeros(p + q), jac=True, method='L-BFGS-B').x; return th[:p], th[p:]
def mnl_pred(Xs, Xo, b, c):
    z = Xs @ b; zo = np.c_[np.ones(len(Xo)), Xo] @ c; mx = np.maximum(z.max(1), zo); ez = np.exp(z - mx[:, None])
    return ez / (ez.sum(1) + np.exp(zo - mx))[:, None]
def wauc(sc):
    S = sc.reshape(-1, 10); Yv = Y[VE]; ok = Yv.sum(1) == 1; s, yv = S[ok], Yv[ok]; sp_ = s[yv][:, None]; neg = ~yv
    return float(((((s < sp_) & neg).sum(1) + 0.5 * ((s == sp_) & neg).sum(1)) / neg.sum(1)).mean())
SEEDS = int(os.environ.get('SEEDS', 2))
def run(name, taste, expo):
    slot = {**taste, **expo, 'rep': vrep}; sk_ = list(slot)
    Xs = np.stack([slot[k] for k in sk_], 1).reshape(nv, 10, -1).astype(np.float64)
    Xo = np.stack([CU['c_hat'][::10], CU['c_n'][::10]], 1).astype(np.float64); P1 = np.zeros((nv, 10))
    for f in range(4):
        b, c = mnl_fit(Xs, Xo, fold != f); P1[fold == f] = mnl_pred(Xs[fold == f], Xo[fold == f], b, c)
    p1 = np.clip(P1.ravel(), 1e-6, 1 - 1e-6); z1 = np.log(p1 / (1 - p1))
    feats = np.column_stack([slot[k] for k in sk_] + [CU['c_hat'], CU['c_n'], vL, np.log1p(n_clk)[vu], z1]).astype(F32)
    rf = np.repeat(fold, 10); p2 = np.zeros(len(vy))
    for sd in range(SEEDS):
        for f in range(4):
            tr, te = rf != f, rf == f
            m = lgb.train(dict(objective='binary', learning_rate=0.03, num_leaves=7, min_data_in_leaf=500, lambda_l2=10, feature_fraction=0.9,
                               bagging_fraction=0.8, bagging_freq=1, seed=sd, verbose=-1, num_threads=int(os.environ.get('NT', 8))),
                          lgb.Dataset(feats[tr], vy[tr], init_score=z1[tr]), 300)
            p2[te] += 1 / (1 + np.exp(-(z1[te] + m.predict(feats[te], raw_score=True)))) / SEEDS
    fa = [roc_auc_score(vy[rf == f], p2[rf == f]) for f in range(4)]
    r = dict(name=name, mg=roc_auc_score(vy, p1), mw=wauc(p1), g=roc_auc_score(vy, p2), w=wauc(p2), folds=fa, p2=p2)
    log(f"{name:28s} MNL global {r['mg']:.5f} within {r['mw']:.5f} | +GBDT global {r['g']:.5f} within {r['w']:.5f}"); return r
EX = expo_est(); log('exposure block done')
res = [run('POINT ' + os.path.basename(os.environ['VPOINT']), point_feats(np.load(os.environ['VPOINT']), 'pt'), EX)]
if os.environ.get('SAMPLES'):
    PP, z = pp_feats(os.environ['SAMPLES']); PPX_ = {k: PP.pop(k) for k in list(PP) if k.startswith('ppx_')}
    res.append(run('PP only', PP, EX))
    res.append(run('POINT + PP', {**point_feats(np.load(os.environ['VPOINT']), 'pt'), **PP}, EX))
    res.append(run('PMEAN (sample-mean dirs)', point_feats(z['mV'], 'pm'), EX))
    if os.environ.get('PPX'):
        ni_ = {'ni': np.log1p(np.bincount(Li, minlength=NI))[vi].astype(F32)}
        res.append(run('POINT + ni (control)', {**point_feats(np.load(os.environ['VPOINT']), 'pt'), **ni_}, EX))
        res.append(run('POINT + PP + PPX + ni', {**point_feats(np.load(os.environ['VPOINT']), 'pt'), **PP, **PPX_, **ni_}, EX))
b0 = res[0]
print('\narm, +GBDT global, within, gain global vs POINT (fold gains), gain within')
for r in res:
    print(f"{r['name']:28s} {r['g']:.5f} {r['w']:.5f} {r['g'] - b0['g']:+.5f} ({' '.join(f'{(a - c) * 1e5:+.0f}' for a, c in zip(r['folds'], b0['folds']))}) {r['w'] - b0['w']:+.5f}")

# R48 (sweep idea 2): where does each arm's gain over POINT sit? within-AUC delta by user click count / clicked-item click count
uc = n_clk[vu].reshape(-1, 10)[:, 0]; icl = np.bincount(Li, minlength=NI)
def wauc_rows(sc, rows):
    S_ = sc.reshape(-1, 10)[rows]; Yv = Y[VE][rows]; ok = Yv.sum(1) == 1; s_, yv = S_[ok], Yv[ok]; sp_ = s_[yv][:, None]; neg = ~yv
    return float(((((s_ < sp_) & neg).sum(1) + 0.5 * ((s_ == sp_) & neg).sum(1)) / neg.sum(1)).mean()), int(ok.sum())
if len(res) > 1:
    ci = np.full(nv, -1); one = Y[VE].sum(1) == 1; ci[one] = icl[C[VE][one][Y[VE][one]]]
    B = [('user clk 0-10', uc <= 10), ('user 11-20', (uc > 10) & (uc <= 20)), ('user 21-40', (uc > 20) & (uc <= 40)), ('user 41+', uc > 40),
         ('item clk 0-3', (ci >= 0) & (ci <= 3)), ('item 4-15', (ci > 3) & (ci <= 15)), ('item 16-60', (ci > 15) & (ci <= 60)), ('item 61+', ci > 60)]
    print('\nwithin-AUC delta vs POINT by bucket (x1e5; n events)')
    for nm, rows in B:
        a0, n0 = wauc_rows(b0['p2'], rows)
        print(f'{nm:14s} n {n0:6d} ' + ' | '.join(f"{r['name'][:18]} {(wauc_rows(r['p2'], rows)[0] - a0) * 1e5:+.0f}" for r in res[1:]))
