# Discoverer round 10: if the sampler's group mix moves with clicks (D7), the current pi_u(t) is better estimated
# from recent slates. Exposure profile e = weighted mean of f over the user's pre-C4 impressions (+ own slate, weight
# of one recent slate), weights exp(-k/h) by slate recency rank k (k=0 newest pre-C4 slate); h = inf is the Q11 form.
#  P1 real vs twin v3 (static pi): standalone within-event AUC of cos(e_h, f_i) on fresh rows of VAL_DAY=4 events
#  P2 real: clogit gate over the tsfx24g bag for cos(e_h, f_i), cos(e_h, f_i) - cos(e_inf, f_i), group-level
#     e_h.m_g, and the recent group share log((n_recent(g)+1)/(n_all(g)+1)) for h = 5 slates
# Leak: pre-C4 impressions (labels never read) + the scored slate. Run from the repo root.
import os, sys, numpy as np
from sklearn.metrics import roc_auc_score as AUC
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from r6_common import *
R = load_real(); cand, Yr, eu, ets, hoff, hitem = (R[k] for k in ('cand', 'Y', 'eu', 'ets', 'hoff', 'hitem')); del R
REPr, _ = rep_flags(cand, hoff, hitem); del hitem, hoff
TW = np.load('data/twin_v3/twin.npz'); TR = np.load('data/twin_v3/truth.npz'); lab = TR['lab']
W = {'real': (cand, Yr.astype(bool), REPr), 'twin': (TW['C'], TW['y'].astype(bool), TW['rep'])}; del TW
vev = first_events(eu, ets, C4, T0 + 7 * DAY); nV = len(vev)
pre = np.flatnonzero(ets < C4); pre = pre[np.lexsort((-ets[pre], eu[pre]))]           # per user newest first
st = np.r_[0, np.flatnonzero(eu[pre][1:] != eu[pre][:-1]) + 1]
rk = np.arange(len(pre)) - np.repeat(st, np.diff(np.r_[st, len(pre)]))
HS = (np.inf, 30.0, 10.0, 3.0)
out = {}
for wn, (C, Y, REP) in W.items():
    Gw, labw, _ = basis(np.r_[np.repeat(eu[pre], 10), np.repeat(eu[vev], 10)], np.r_[C[pre].ravel(), C[vev].ravel()])
    Uv = eu[vev]; Cv = C[vev]; Yv = Y[vev]; fresh = ~REP[vev]; own = Gw[Cv].sum(1)
    res = {}
    for h in HS:
        w = np.ones(len(pre)) if np.isinf(h) else np.exp(-rk / h)
        Esum = user_sum(np.repeat(eu[pre], 10), C[pre].ravel(), Gw * 0 + Gw) if False else None
        M = np.zeros((NU, Gw.shape[1])); np.add.at(M, eu[pre], w[:, None] * Gw[C[pre]].sum(1))
        wsum = np.bincount(eu[pre], weights=w, minlength=NU)
        e = unit((M[Uv] + own) / (wsum[Uv] + 1)[:, None])
        sc = np.einsum('bd,bkd->bk', e, Gw[Cv]); res[h] = sc
        print(f'P1 {wn}: h={h:g} slates: within (fresh) {within_auc(sc, Yv, fresh):.4f}', flush=True)
    d = res[5.0] if 5.0 in res else res[10.0]
    print(f'P1 {wn}: recent(h=10) - all: within of the difference {within_auc(res[10.0] - res[np.inf], Yv, fresh):.4f}; '
          f'taste-free combo all+0.5*recent {within_auc(res[np.inf] + 0.5 * res[10.0], Yv, fresh):.4f}', flush=True)
    if wn == 'real':
        out = dict(res=res, Gw=Gw, labw=labw)
log('P1 done')

# ================================================================== P2 real gate over the bag
T = np.load('data/train.npz')
Rva = np.load('data/pt2tsx24g_Rva.npy'); y = np.load('data/pt2tsx24g_yva.npy').astype(np.float64)
bag = np.load('data/pt2tsx24g_pva_bag.npy').astype(np.float64); z0 = np.log(np.clip(bag, 1e-6, 1 - 1e-6) / (1 - np.clip(bag, 1e-6, 1 - 1e-6)))
u_r = T['r_user'][Rva].astype(np.int64); it_r = T['r_item'][Rva].astype(np.int64)
# map val rows to (vev, slot): val events are the same first events; match by (user, item)
key_v = eu[vev].astype(np.int64)[:, None] * NI + cand[vev]
pos = {}
order_v = np.argsort(eu[vev]); uv_sorted = eu[vev][order_v]
ev_of_row = order_v[np.searchsorted(uv_sorted, u_r)]
assert (eu[vev][ev_of_row] == u_r).all()
slot = np.argmax(cand[vev][ev_of_row] == it_r[:, None], 1); assert (cand[vev][ev_of_row, slot] == it_r).all()
Gw, labw = out['Gw'], out['labw']
src = {}
for h in (30.0, 10.0, 3.0):
    src[f'cos_h{h:g}'] = out['res'][h][ev_of_row, slot]
    src[f'dcos_h{h:g}'] = (out['res'][h] - out['res'][np.inf])[ev_of_row, slot]
# recent group share (last 5 slates) vs all
gp = labw[cand[pre]]; okg = gp >= 0
n_all = np.zeros(NU * K); n_rec = np.zeros(NU * K)
uu_ = np.repeat(eu[pre], 10).reshape(-1, 10)
np.add.at(n_all, uu_[okg] * K + gp[okg], 1)
rec = (rk < 5)[:, None] & okg; np.add.at(n_rec, uu_[rec] * K + gp[rec], 1)
gi = np.maximum(labw[it_r], 0)
src['grp_recent5'] = np.log((n_rec[u_r * K + gi] + 0.5) / (np.bincount(eu[pre][rk < 5], minlength=NU)[u_r] * 10 + 10)) \
    - np.log((n_all[u_r * K + gi] + 0.5) / (np.bincount(eu[pre], minlength=NU)[u_r] * 10 + 10))
Uall = u_r[::10]; fold_all = (Uall * 2654435761 % 1000003) % 2
uA, invA = np.unique(u_r, return_inverse=True); rng = np.random.default_rng(1)
WA = [np.bincount(rng.integers(0, len(uA), len(uA)), minlength=len(uA)).astype(np.int32)[invA] for _ in range(100)]
g0 = AUC(y, z0); g0b = np.array([AUC(y, z0, sample_weight=w) for w in WA])
Yall = y.reshape(-1, 10); Zall = z0.reshape(-1, 10); ok = (Yall.sum(1) >= 1) & (Yall.sum(1) <= 9)
Y, Z, U = Yall[ok], Zall[ok], Uall[ok]; fold = fold_all[ok]
uu, inv = np.unique(U, return_inverse=True); rng = np.random.default_rng(0)
Wb = [np.bincount(rng.integers(0, len(uu), len(uu)), minlength=len(uu))[inv] for _ in range(200)]
def ev_auc(Y, S_):
    sp_ = (S_ * Y).sum(1) / Y.sum(1); neg = Y == 0
    return (((S_ < sp_[:, None]) & neg).sum(1) + 0.5 * ((S_ == sp_[:, None]) & neg).sum(1)) / neg.sum(1)
def fit(Zt, Xt, Yt):
    D = np.concatenate([Zt[..., None], Xt], -1); th = np.zeros(D.shape[-1]); th[0] = 1.0; n = Yt.sum(1)
    for _ in range(30):
        Lg = D @ th; Lg -= Lg.max(1, keepdims=True); Pp = np.exp(Lg); Pp /= Pp.sum(1, keepdims=True)
        Ed = (Pp[..., None] * D).sum(1); g = ((Yt[..., None] * D).sum(1) - n[:, None] * Ed).sum(0)
        H = (n[:, None, None] * (np.einsum('bk,bki,bkj->bij', Pp, D, D) - Ed[:, :, None] * Ed[:, None, :])).sum(0)
        s_ = np.linalg.solve(H + 1e-6 * np.eye(len(th)), g); th += s_
        if np.abs(s_).max() < 1e-7: break
    return th
def prep(v):
    x = v.reshape(-1, 10).astype(np.float64); x = x - x.mean(1, keepdims=True); return x / (x[ok].std() + 1e-12)
S0 = np.empty_like(Z)
for f in (0, 1):
    th = fit(Z[fold != f], np.zeros(Z[fold != f].shape + (0,)), Y[fold != f]); S0[fold == f] = th[0] * Z[fold == f]
a0 = ev_auc(Y, S0)
sets = {k: [k] for k in src}; sets['dcos all h'] = ['dcos_h30', 'dcos_h10', 'dcos_h3']
for nm, ks in sets.items():
    Xf = np.stack([prep(src[k]) for k in ks], -1); X = Xf[ok]; S_ = np.empty_like(Z); zg = Zall.copy(); ths = []
    for f in (0, 1):
        th = fit(Z[fold != f], X[fold != f], Y[fold != f]); ths.append(th)
        S_[fold == f] = th[0] * Z[fold == f] + X[fold == f] @ th[1:]
        mm = fold_all == f; zg[mm] = Zall[mm] + Xf[mm] @ (th[1:] / th[0])
    d = ev_auc(Y, S_) - a0; bs = [np.average(d, weights=w) for w in Wb]
    zg = zg.ravel(); dg = np.array([AUC(y, zg, sample_weight=w) for w in WA]) - g0b
    print(f'  P2 {nm:12s} theta/a {"/".join(f"{t[1]/t[0]:+.3f}" for t in ths) if len(ks) == 1 else "-":15s} '
          f'dWithin {d.mean():+.5f} [{np.percentile(bs, 2.5):+.5f}, {np.percentile(bs, 97.5):+.5f}]  '
          f'dGlobal {AUC(y, zg) - g0:+.5f} [{np.percentile(dg, 2.5):+.5f}, {np.percentile(dg, 97.5):+.5f}]', flush=True)
log('done')
