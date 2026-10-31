# Discoverer round 11: two untested angles, real vs twin v3 and as residuals over the production exposure bag.
#   A  no-click propensity drift across days: user-day has-click residual (rate on day d minus the user's all-days
#      rate) correlated across day pairs, by lag. Twin v3 has a static c_u, so its lag curve is the null.
#   B  event-level drift columns (pre-C4 events and their labels only) as a global-AUC residual over tsfx24g:
#      logit p' = a + b*z0 + th*x vs logit p' = a + b*z0, cross-fitted 2-fold by user, 100-draw user bootstrap.
#   C  delay x exposure: clogit gate (r10_resid T2 frame) for Q11 exposure columns x log1p(hrs_since_cut).
# Leak: pre-C4 train events (impressions + labels before the cutoff), the val slates (label-free), val labels only as
# the outcome, cross-fitted by user. Run from the repo root.
import os, sys, numpy as np
from sklearn.metrics import roc_auc_score as AUC
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from r6_common import *

R = load_real(); Yr = R['Y']; eu = R['eu']; ets = R['ets']; del R
TW = np.load('data/twin_v3/twin.npz'); Yt = TW['y']; del TW
day = ((ets - T0) // DAY).astype(np.int64); ND = int(day.max()) + 1
log(f'events {len(eu):,}; days {ND}; mem {mem()}')

# ================================================================== A
for wn, Y in (('real', Yr), ('twin', Yt)):
    has = Y.any(1).astype(np.float64)
    key = eu * ND + day
    n = np.bincount(key, minlength=(eu.max() + 1) * ND).reshape(-1, ND); s = np.bincount(key, has, minlength=n.size).reshape(-1, ND)
    nu = n.sum(1); m = s.sum(1) / np.maximum(nu, 1)
    ok = n >= 3
    r = np.where(ok, s / np.maximum(n, 1) - m[:, None], 0.0)
    out = []
    for L in range(1, ND):
        a, b = ok[:, :-L], ok[:, L:]; both = a & b
        pr = (r[:, :-L] * r[:, L:])[both]; out.append((L, pr.mean(), pr.std() / np.sqrt(len(pr)), len(pr)))
    print(f'A {wn}: user-day residual cov by lag ' + ' | '.join(f'L{L} {v:+.5f}±{e:.5f} (n {k:,})' for L, v, e, k in out), flush=True)

# ================================================================== B
Rva = np.load('data/pt2tsx24g_Rva.npy'); y = np.load('data/pt2tsx24g_yva.npy').astype(np.float64)
bag = np.load('data/pt2tsx24g_pva_bag.npy').astype(np.float64)
z0 = np.log(np.clip(bag, 1e-6, 1 - 1e-6) / (1 - np.clip(bag, 1e-6, 1 - 1e-6)))
T = np.load('data/train.npz'); r_ev = T['r_ev']; r_user = T['r_user']
u = r_user[Rva].astype(np.int64); nR = len(y)
Uall = u[::10]; fold_all = (Uall * 2654435761 % 1000003) % 2; fold_r = np.repeat(fold_all, 10)
uA, invA = np.unique(u, return_inverse=True); rng = np.random.default_rng(1)
WA = [np.bincount(rng.integers(0, len(uA), len(uA)), minlength=len(uA)).astype(np.int32)[invA] for _ in range(100)]
g0 = AUC(y, z0); g0b = np.array([AUC(y, z0, sample_weight=w) for w in WA])
has = Yr.any(1).astype(np.float64); pre = ets < C4
NU_ = eu.max() + 1
def rate(mask, k=3.0):
    nn = np.bincount(eu[mask], minlength=NU_).astype(np.float64); ss = np.bincount(eu[mask], has[mask], minlength=NU_)
    return nn, ss
nA, sA = rate(pre); mg = sA.sum() / nA.sum()
rall = (sA + 3 * mg) / (nA + 3)
cols = {}
for h in (24, 72):
    nn, ss = rate(pre & (ets >= C4 - h * 3600)); rr = (ss + 5 * rall) / (nn + 5); cols[f'drift{h}'] = rr - rall
# last pre-C4 event's has-click and a per-user day trend (days 0..3)
o = np.flatnonzero(pre); o = o[np.lexsort((ets[o], eu[o]))]; lastm = np.r_[eu[o][1:] != eu[o][:-1], True]
last = np.full(NU_, np.nan); last[eu[o][lastm]] = has[o][lastm]; cols['last_has'] = np.nan_to_num(last - rall, nan=0.0)
dk = eu[pre] * 4 + day[pre]; dn = np.bincount(dk, minlength=NU_ * 4).reshape(-1, 4); ds = np.bincount(dk, has[pre], minlength=NU_ * 4).reshape(-1, 4)
w_ = (dn >= 2).astype(np.float64); rd = np.where(dn > 0, ds / np.maximum(dn, 1), 0.0); tt = np.arange(4.0)
sw = w_.sum(1); tm = ((w_ * tt).sum(1) / np.maximum(sw, 1))[:, None]
slope = (w_ * (tt - tm) * rd).sum(1) / np.maximum((w_ * (tt - tm) ** 2).sum(1), 1e-9); slope[sw < 2] = 0
cols['trend'] = slope
def logit_fit(D, yy, iters=25):
    th = np.zeros(D.shape[1])
    for _ in range(iters):
        p = 1 / (1 + np.exp(-(D @ th))); g = D.T @ (yy - p); H = (D * (p * (1 - p))[:, None]).T @ D
        st = np.linalg.solve(H + 1e-6 * np.eye(len(th)), g); th += st
        if np.abs(st).max() < 1e-8: break
    return th
def gl(D):
    zz = np.empty(nR); ths = []
    for f in (0, 1):
        th = logit_fit(D[fold_r != f], y[fold_r != f]); zz[fold_r == f] = D[fold_r == f] @ th; ths.append(th)
    return zz, ths
one = np.ones(nR); zb, _ = gl(np.column_stack([one, z0])); gb = np.array([AUC(y, zb, sample_weight=w) for w in WA])
print(f'B rows {nR:,}; bag {g0:.5f}; affine base {AUC(y, zb):.5f}', flush=True)
sets = {k: [k] for k in cols}; sets['all 4'] = list(cols)
for nm, ks in sets.items():
    X = np.column_stack([cols[k][u] for k in ks]); X = (X - X.mean(0)) / (X.std(0) + 1e-12)
    zz, ths = gl(np.column_stack([one, z0, X])); d = np.array([AUC(y, zz, sample_weight=w) for w in WA]) - gb
    print(f'  B {nm:9s} th {"/".join(f"{t[2]:+.3f}" for t in ths)}  dGlobal {AUC(y, zz) - AUC(y, zb):+.5f} '
          f'[{np.percentile(d, 2.5):+.5f}, {np.percentile(d, 97.5):+.5f}]', flush=True)

# ================================================================== C
Xc = np.load('data/spec/pt2tsn24_Xva.npy', mmap_mode='r'); cn = open('data/spec/pt2tsn24_cols.txt').read().split()
ld = np.log1p(np.asarray(Xc[:, cn.index('hrs_since_cut')], np.float64)); ld = ld - ld.mean()
EX = np.load('data/r5b_expo_spec_va.npy'); en = open('data/r5b_expo_cols.txt').read().split()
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
print(f'C clicked events {len(Y):,}; control within {a0.mean():.5f}', flush=True)
ex = lambda k: EX[:, en.index(k)].astype(np.float64)
base = [k for k in en if not k.endswith(('_dmax', '_rk')) and not k.startswith('exd')]
src = {f'{k}_x_ld': ex(k) * ld for k in base}
sets = {k: [k] for k in src}; sets['all base x ld'] = list(src)
for nm, ks in sets.items():
    Xf = np.stack([prep(src[k]) for k in ks], -1); X = Xf[ok]; S_ = np.empty_like(Z); zg = Zall.copy(); ths = []
    for f in (0, 1):
        th = fit(Z[fold != f], X[fold != f], Y[fold != f]); ths.append(th)
        S_[fold == f] = th[0] * Z[fold == f] + X[fold == f] @ th[1:]
        mm = fold_all == f; zg[mm] = Zall[mm] + Xf[mm] @ (th[1:] / th[0])
    d = ev_auc(Y, S_) - a0; bs = [np.average(d, weights=w) for w in W]
    zg = zg.ravel(); dg = np.array([AUC(y, zg, sample_weight=w) for w in WA]) - g0b
    print(f'  C {nm:16s} theta/a {"/".join(f"{t[1]/t[0]:+.3f}" for t in ths) if len(ks) == 1 else "-":15s} '
          f'dWithin {d.mean():+.5f} [{np.percentile(bs, 2.5):+.5f}, {np.percentile(bs, 97.5):+.5f}]  '
          f'dGlobal {AUC(y, zg) - g0:+.5f} [{np.percentile(dg, 2.5):+.5f}, {np.percentile(dg, 97.5):+.5f}]', flush=True)
log(f'done; mem {mem()}')
