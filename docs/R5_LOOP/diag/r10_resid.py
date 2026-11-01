# Discoverer round 10: residual scan of the production exposure bag (tsfx24g, VAL_DAY=4, 479,280 rows).
#   T1 per-cohort affine recalibration logit p' = alpha_c + a_c * logit(bag), cohorts = h_len x delay (20) and
#      u_imp x delay (20); cross-fitted 2-fold by user; global AUC vs the bag; 100-draw paired user bootstrap.
#      (Re-check of PT s18 "+0.00015 event-level recalibration" on the old LGB, now on the exposure bag.)
#   T2 conditional-logit gate (as r5l_q23_clogit.py) for new columns:
#      gct    group-conditional taste: cos(q_g, s_i) - cos(q, s_i), q_g = unit(sum of the user's pre-C4 clicked
#             sphere vectors in the candidate's group + 2 q), and log1p(n clicks in that group)
#      replpi repeat x E[log pi_u(g)] (Q23 g_lpi)
#      skipt  never-clicked prior showing of the same item to the same user: indicator, log hours since, count
# Leak: pre-C4 clicks (history clicks with ts < C4), pre-C4 impressions, the val slates (label-free); val labels only
# as the outcome, cross-fitted by user. Run from the repo root.
import os, sys, numpy as np
from sklearn.metrics import roc_auc_score as AUC
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from r6_common import *

T = np.load('data/train.npz')
Rva = np.load('data/pt2tsx24g_Rva.npy'); y = np.load('data/pt2tsx24g_yva.npy').astype(np.float64)
bag = np.load('data/pt2tsx24g_pva_bag.npy').astype(np.float64)
z0 = np.log(np.clip(bag, 1e-6, 1 - 1e-6) / (1 - np.clip(bag, 1e-6, 1 - 1e-6)))
r_user = T['r_user']; r_item = T['r_item']; r_ev = T['r_ev']; e_ts = T['e_ts']
u = r_user[Rva].astype(np.int64); it = r_item[Rva].astype(np.int64); ev_ts = e_ts[r_ev[Rva]]
Xc = np.load('data/spec/pt2tsn24_Xva.npy', mmap_mode='r'); cols = open('data/spec/pt2tsn24_cols.txt').read().split()
col = lambda n: np.asarray(Xc[:, cols.index(n)], np.float64)
delay = col('hrs_since_cut'); hlen = col('h_len'); uimp = col('u_imp'); inh = col('in_hist_cnt')
nR = len(y); nEv = nR // 10
Uall = u[::10]; fold_all = (Uall * 2654435761 % 1000003) % 2; fold_r = np.repeat(fold_all, 10)
uA, invA = np.unique(u, return_inverse=True); rng = np.random.default_rng(1)
WA = [np.bincount(rng.integers(0, len(uA), len(uA)), minlength=len(uA)).astype(np.int32)[invA] for _ in range(100)]
g0 = AUC(y, z0); g0b = np.array([AUC(y, z0, sample_weight=w) for w in WA])
log(f'rows {nR:,}; bag global {g0:.5f}; mem {mem()}')

# ================================================================== T1 per-cohort affine
def logit_fit(D, yy, iters=25):
    th = np.zeros(D.shape[1])
    for _ in range(iters):
        p = 1 / (1 + np.exp(-(D @ th))); g = D.T @ (yy - p); H = (D * (p * (1 - p))[:, None]).T @ D
        st = np.linalg.solve(H + 1e-6 * np.eye(len(th)), g); th += st
        if np.abs(st).max() < 1e-8: break
    return th
db = np.searchsorted([12, 24, 48], delay, side='right')
hb = np.searchsorted([0.5, 4.5, 9.5, 19.5], hlen)
ub = np.searchsorted(np.quantile(uimp[::10], [0.2, 0.4, 0.6, 0.8]), uimp)
for nm, coh in (('h_len x delay', hb * 4 + db), ('u_imp x delay', ub * 4 + db), ('delay only', db), ('h_len only', hb)):
    nc = coh.max() + 1; Oh = np.eye(nc)[coh]; D = np.concatenate([Oh, Oh * z0[:, None]], 1)
    zz = np.empty(nR)
    for f in (0, 1):
        th = logit_fit(D[fold_r != f], y[fold_r != f]); zz[fold_r == f] = D[fold_r == f] @ th
    d = np.array([AUC(y, zz, sample_weight=w) for w in WA]) - g0b
    # intercept-only version (has-click level shift per cohort, slope common)
    D2 = np.concatenate([Oh, z0[:, None]], 1); zi = np.empty(nR)
    for f in (0, 1):
        th2 = logit_fit(D2[fold_r != f], y[fold_r != f]); zi[fold_r == f] = D2[fold_r == f] @ th2
    d2 = np.array([AUC(y, zi, sample_weight=w) for w in WA]) - g0b
    th = logit_fit(D, y)
    print(f'T1 {nm:14s} ({nc} cohorts): affine dGlobal {AUC(y, zz) - g0:+.5f} [{np.percentile(d, 2.5):+.5f}, {np.percentile(d, 97.5):+.5f}]; '
          f'shift-only {AUC(y, zi) - g0:+.5f} [{np.percentile(d2, 2.5):+.5f}, {np.percentile(d2, 97.5):+.5f}]; '
          f'slopes {np.round(th[nc:], 3).tolist()}', flush=True)
del D, Oh, D2

# ================================================================== T2 inputs
C4_ = C4
# pre-C4 click log from the train histories, dedup by (u, i, minute)
hoff = T['h_off']; hitem = T['h_item']; hts = T['h_ts']; e_user = T['e_user']
hu = e_user[np.repeat(np.arange(len(e_user)), np.diff(hoff))].astype(np.int64)
m = hts < C4_; key = np.unique((hu[m] * NI + hitem[m]) * 2**22 + (hts[m] - hts[m].min()) // 60)
cu = (key // 2**22) // NI; ci = ((key // 2**22) % NI).astype(np.int64); del key, hu, m
log(f'pre-C4 clicks {len(cu):,}')
# groups at c4 (impressions < C4 + the val slates), as Q23
r_ts = e_ts[r_ev]; mb = r_ts < C4_
G, lab, ni = basis(np.r_[r_user[mb], u], np.r_[r_item[mb], it]); del G
S = np.load(f'data/sphfit_c{C4_}_k24_prod.npy').astype(np.float64); S = unit(S)
q = unit(user_sum(cu, ci, S))                                            # all-click taste
gi = lab[ci]; okc = gi >= 0
Qg = np.zeros((NU * K, 8)); np.add.at(Qg, cu[okc] * K + gi[okc], S[ci[okc]])
ng = np.bincount(cu[okc] * K + gi[okc], minlength=NU * K).astype(np.float64)
gc = np.maximum(lab[it], 0); idx = u * K + gc
qg = unit(Qg[idx] + 2.0 * q[u])
gct = (qg * S[it]).sum(1) - (q[u] * S[it]).sum(1); lng = np.log1p(ng[idx])
gct_raw = np.where(ng[idx] > 0, (unit(Qg[idx]) * S[it]).sum(1), 0.0)
base_taste = (q[u] * S[it]).sum(1)
del Qg
# repeat x lpi
Q23 = np.load('data/r5l_q23_va.npz'); replpi = (inh > 0) * Q23['g_lpi']
# prior never-clicked showings of the same item to the same user (train rows before C4)
kk = r_user[mb].astype(np.int64) * NI + r_item[mb]; tt = r_ts[mb]; cl = T['r_click'][mb]
o = np.argsort(kk, kind='stable'); kk, tt, cl = kk[o], tt[o], cl[o]; del o
uk, st = np.unique(kk, return_index=True); last = np.maximum.reduceat(tt, st); nimp = np.diff(np.r_[st, len(kk)]); nclk = np.add.reduceat(cl.astype(np.int64), st)
del kk, tt, cl
qk = u * NI + it; p_ = np.clip(np.searchsorted(uk, qk), 0, len(uk) - 1); hit = uk[p_] == qk
sk = hit & (nclk[p_] == 0)
skip_ind = sk.astype(float); skip_lh = np.where(sk, np.log1p((ev_ts - last[p_]) / 3600), 0.0); skip_n = np.where(sk, nimp[p_], 0).astype(float)
print(f'T2 inputs: gct sd {gct.std():.4f}, rows with >=1 own-group click {(ng[idx] > 0).mean():.3f}; '
      f'skip-shown rows {sk.mean():.4f}; repeat rows {(inh > 0).mean():.4f}', flush=True)
# standalone within-event AUC (fresh rows) of the taste forms
Y2 = y.reshape(-1, 10).astype(bool); fresh = (inh == 0).reshape(-1, 10)
print(f'   within (fresh, 1 click): base taste {within_auc(base_taste.reshape(-1, 10), Y2, fresh):.4f}; '
      f'q_g shrunk {within_auc((qg * S[it]).sum(1).reshape(-1, 10), Y2, fresh):.4f}; '
      f'q_g raw (0 if none) {within_auc(gct_raw.reshape(-1, 10), Y2, fresh):.4f}', flush=True)

# ================================================================== T2 clogit gate (r5l_q23_clogit.py)
Yall = y.reshape(-1, 10); Zall = z0.reshape(-1, 10)
ok = (Yall.sum(1) >= 1) & (Yall.sum(1) <= 9)
Y, Z, U = Yall[ok], Zall[ok], Uall[ok]; fold = fold_all[ok]
uu, inv = np.unique(U, return_inverse=True); rng = np.random.default_rng(0)
W = [np.bincount(rng.integers(0, len(uu), len(uu)), minlength=len(uu))[inv] for _ in range(200)]
def ev_auc(Y, S_):
    sp_ = (S_ * Y).sum(1) / Y.sum(1); neg = Y == 0
    return (((S_ < sp_[:, None]) & neg).sum(1) + 0.5 * ((S_ == sp_[:, None]) & neg).sum(1)) / neg.sum(1)
def fit(Zt, Xt, Yt):
    D = np.concatenate([Zt[..., None], Xt], -1); th = np.zeros(D.shape[-1]); th[0] = 1.0; n = Yt.sum(1)
    for _ in range(30):
        L = D @ th; L -= L.max(1, keepdims=True); P = np.exp(L); P /= P.sum(1, keepdims=True)
        Ed = (P[..., None] * D).sum(1)
        g = ((Yt[..., None] * D).sum(1) - n[:, None] * Ed).sum(0)
        H = (n[:, None, None] * (np.einsum('bk,bki,bkj->bij', P, D, D) - Ed[:, :, None] * Ed[:, None, :])).sum(0)
        st_ = np.linalg.solve(H + 1e-6 * np.eye(len(th)), g); th += st_
        if np.abs(st_).max() < 1e-7: break
    return th
def prep(v):
    x = v.reshape(-1, 10).astype(np.float64); x = x - x.mean(1, keepdims=True); return x / (x[ok].std() + 1e-12)
S0 = np.empty_like(Z)
for f in (0, 1):
    th = fit(Z[fold != f], np.zeros(Z[fold != f].shape + (0,)), Y[fold != f]); S0[fold == f] = th[0] * Z[fold == f]
a0 = ev_auc(Y, S0)
print(f'clicked events {len(Y):,}; control within {a0.mean():.5f}', flush=True)
src = dict(gct=gct, lng=lng, gct_raw=gct_raw, replpi=replpi, skip_ind=skip_ind, skip_lh=skip_lh, skip_n=skip_n,
           gct_x_lng=gct * lng)
sets = {k: [k] for k in src}
sets['gct+lng+gct_x_lng'] = ['gct', 'lng', 'gct_x_lng']
sets['skip all 3'] = ['skip_ind', 'skip_lh', 'skip_n']
for nm, ks in sets.items():
    Xf = np.stack([prep(src[k]) for k in ks], -1); X = Xf[ok]; S_ = np.empty_like(Z); zg = Zall.copy(); ths = []
    for f in (0, 1):
        th = fit(Z[fold != f], X[fold != f], Y[fold != f]); ths.append(th)
        S_[fold == f] = th[0] * Z[fold == f] + X[fold == f] @ th[1:]
        mm = fold_all == f; zg[mm] = Zall[mm] + Xf[mm] @ (th[1:] / th[0])
    d = ev_auc(Y, S_) - a0; bs = [np.average(d, weights=w) for w in W]
    zg = zg.ravel(); dg = np.array([AUC(y, zg, sample_weight=w) for w in WA]) - g0b
    print(f'  {nm:20s} theta/a {"/".join(f"{t[1]/t[0]:+.3f}" for t in ths) if len(ks) == 1 else "-":15s} '
          f'dWithin {d.mean():+.5f} [{np.percentile(bs, 2.5):+.5f}, {np.percentile(bs, 97.5):+.5f}]  '
          f'dGlobal {AUC(y, zg) - g0:+.5f} [{np.percentile(dg, 2.5):+.5f}, {np.percentile(dg, 97.5):+.5f}]', flush=True)
log(f'done; mem {mem()}')
