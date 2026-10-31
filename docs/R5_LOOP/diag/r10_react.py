# Discoverer round 10: the sampler reacts to clicks (D7 in r10_adapt.py). Here:
#  R1 (real vs twin) next-slate fresh items: within the clicked item's group, is the pick tilted toward the clicked
#     item itself (cos of f, item-to-item) beyond the group share? Control: a skipped item of the same event.
#  R2 does the boost accumulate? next-slate share excess of group g by the number of the user's last-5 clicks in g
#  R3 (real, VAL_DAY=4) clogit gate over the tsfx24g bag for click-reaction columns, cross-fitted by user:
#     rc_n5   # of the user's last 5 pre-C4 clicks in the candidate's group, rc_last  last click in the same group,
#     rc_dec  sum over pre-C4 clicks in the group of exp(-k/5) by click recency rank k,
#     rc_fcos max cos(f_i, f of the last 5 clicks) (impression basis, item-to-item), rc_fcos1 vs the last click
# Leak: pre-C4 clicks, pre-C4 impressions and the val slates (label-free). Run from the repo root.
import os, sys, numpy as np
from sklearn.metrics import roc_auc_score as AUC
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from r6_common import *
R = load_real(); cand, Yr, eu, ets, hoff, hitem = (R[k] for k in ('cand', 'Y', 'eu', 'ets', 'hoff', 'hitem')); del R
REPr, _ = rep_flags(cand, hoff, hitem); del hitem, hoff
TW = np.load('data/twin_v3/twin.npz'); TR = np.load('data/twin_v3/truth.npz'); lab = TR['lab']; G = TR['G'].astype(np.float32)
W = {'real': (cand, Yr.astype(bool), REPr), 'twin': (TW['C'], TW['y'].astype(bool), TW['rep'])}; del TW
nE = len(eu); order = np.lexsort((ets, eu)); ue = eu[order]
P = np.full(nE, -1, np.int64); P[order[1:]] = np.where(ue[1:] == ue[:-1], order[:-1], -1)
gap = np.where(P >= 0, (ets - ets[np.maximum(P, 0)]) / 3600, np.nan)
rng = np.random.default_rng(0)
for wn, (C, Y, REP) in W.items():
    L = lab[C]; fr = ~REP & (L >= 0); has = Y.any(1); kc = Y.argmax(1)
    e = np.flatnonzero((P >= 0) & (gap < 12)); pp = P[e]
    ok = has[pp] & fr[pp, kc[pp]]; e, pp = e[ok], pp[ok]
    ci = C[pp, kc[pp]]; gcl = lab[ci]
    rot = rng.integers(0, 10, len(pp)); idx = (rot[:, None] + np.arange(10)[None]) % 10
    sk = (~Y[pp] & fr[pp])[np.arange(len(pp))[:, None], idx]; okk = sk.any(1)
    si = C[pp, idx[np.arange(len(pp)), sk.argmax(1)]]
    e, pp, ci, si, gcl = e[okk], pp[okk], ci[okk], si[okk], gcl[okk]
    Cn = C[e]; Fn = fr[e]; Ln = L[e]
    cos_c = np.einsum('bkd,bd->bk', G[Cn], G[ci]); cos_s = np.einsum('bkd,bd->bk', G[Cn], G[si])
    same_c = (Ln == gcl[:, None]) & Fn; same_s = (Ln == lab[si][:, None]) & Fn
    print(f'R1 {wn}: pairs {len(e):,}; next-slate fresh slots in the clicked group: mean cos to clicked {cos_c[same_c].mean():.4f} '
          f'| in the skipped item group: cos to skipped {cos_s[same_s].mean():.4f}; '
          f'other-group slots: cos to clicked {cos_c[Fn & ~same_c].mean():.4f}, to skipped {cos_s[Fn & ~same_s].mean():.4f}', flush=True)
    # R2
    cnt = np.zeros((nE, K), np.int16); np.add.at(cnt, (np.repeat(np.arange(nE), 10)[fr.ravel()], L[fr]), 1); nf = cnt.sum(1)
    ucnt = np.zeros((NU, K)); np.add.at(ucnt, eu, cnt); un = ucnt.sum(1)
    gev = np.full(nE, -1, np.int16); ce = np.flatnonzero(has); gev[ce] = np.where(fr[ce, kc[ce]], L[ce, kc[ce]], -1)
    last5 = np.full((nE, 5), -1, np.int16); cur_u = -1; b = []
    for j in order:
        if eu[j] != cur_u: cur_u = eu[j]; b = []
        t = b[-5:][::-1]; last5[j, :len(t)] = t
        if gev[j] >= 0: b.append(int(gev[j]))
    ev = np.flatnonzero((nf > 0) & (un[eu] - nf >= 30))
    num = np.zeros(4); den = np.zeros(4)
    for j in range(K):
        nin = np.minimum((last5[ev] == j).sum(1), 3)
        x = cnt[ev, j] / nf[ev] - (ucnt[eu[ev], j] - cnt[ev, j]) / (un[eu[ev]] - nf[ev])
        num += np.bincount(nin, weights=x, minlength=4); den += np.bincount(nin, minlength=4)
    print(f'R2 {wn}: next-slate share excess of g by # of last-5 clicks in g (0/1/2/3+): ' +
          ' '.join(f'{num[i] / den[i]:+.4f} (n {int(den[i]):,})' for i in range(4)), flush=True)
    del cnt, ucnt, last5
log('generator part done')

# ================================================================== R3 real val gate
T = np.load('data/train.npz')
Rva = np.load('data/pt2tsx24g_Rva.npy'); y = np.load('data/pt2tsx24g_yva.npy').astype(np.float64)
bag = np.load('data/pt2tsx24g_pva_bag.npy').astype(np.float64); z0 = np.log(np.clip(bag, 1e-6, 1 - 1e-6) / (1 - np.clip(bag, 1e-6, 1 - 1e-6)))
r_user = T['r_user']; r_item = T['r_item']; r_ev = T['r_ev']; e_ts = T['e_ts']
u = r_user[Rva].astype(np.int64); it = r_item[Rva].astype(np.int64)
r_ts = e_ts[r_ev]; mb = r_ts < C4
Gc, labc, _ = basis(np.r_[r_user[mb], u], np.r_[r_item[mb], it])
hoff_ = T['h_off']; e_user = T['e_user']
hu = e_user[np.repeat(np.arange(len(e_user)), np.diff(hoff_))].astype(np.int64); hi_ = T['h_item'].astype(np.int64); ht = T['h_ts']
m = ht < C4; key = np.unique((hu[m] * NI + hi_[m]) * 2**22 + (ht[m] - ht[m].min()) // 60); del hu, hi_, ht
cu = (key // 2**22) // NI; ci_ = (key // 2**22) % NI; ct = key % 2**22; del key
o = np.lexsort((-ct, cu)); cu, ci_ = cu[o], ci_[o]
st = np.r_[0, np.flatnonzero(cu[1:] != cu[:-1]) + 1]; rk = np.arange(len(cu)) - np.repeat(st, np.diff(np.r_[st, len(cu)]))
LAST = np.full((NU, 5), -1, np.int64); s5 = rk < 5; LAST[cu[s5], rk[s5]] = ci_[s5]
gl = np.where(LAST >= 0, labc[np.maximum(LAST, 0)], -2)
gi = labc[it]
rc_n5 = (gl[u] == gi[:, None]).sum(1).astype(float); rc_last = (gl[u, 0] == gi).astype(float)
dec = np.zeros(NU * K); okc = labc[ci_] >= 0
np.add.at(dec, cu[okc] * K + labc[ci_][okc], np.exp(-rk[okc] / 5.0)); rc_dec = dec[u * K + np.maximum(gi, 0)]
FL = np.where((LAST[u] >= 0)[..., None], Gc[np.maximum(LAST[u], 0)], 0)
cs = np.einsum('nkd,nd->nk', FL, Gc[it]); cs[LAST[u] < 0] = -1
rc_fcos = cs.max(1); rc_fcos1 = cs[:, 0]
del FL, cs, dec
Uall = u[::10]; fold_all = (Uall * 2654435761 % 1000003) % 2
uA, invA = np.unique(u, return_inverse=True); rng = np.random.default_rng(1)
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
Y2 = y.reshape(-1, 10).astype(bool); inh = np.asarray(np.load('data/spec/pt2tsn24_Xva.npy', mmap_mode='r')[:, 26]).reshape(-1, 10) == 0
src = dict(rc_n5=rc_n5, rc_last=rc_last, rc_dec=rc_dec, rc_fcos=rc_fcos, rc_fcos1=rc_fcos1)
for k, v in src.items(): print(f'R3 standalone within (fresh): {k} {within_auc(v.reshape(-1, 10), Y2, inh):.4f}', flush=True)
sets = {k: [k] for k in src}; sets['all 5'] = list(src)
for nm, ks in sets.items():
    Xf = np.stack([prep(src[k]) for k in ks], -1); X = Xf[ok]; S_ = np.empty_like(Z); zg = Zall.copy(); ths = []
    for f in (0, 1):
        th = fit(Z[fold != f], X[fold != f], Y[fold != f]); ths.append(th)
        S_[fold == f] = th[0] * Z[fold == f] + X[fold == f] @ th[1:]
        mm = fold_all == f; zg[mm] = Zall[mm] + Xf[mm] @ (th[1:] / th[0])
    d = ev_auc(Y, S_) - a0; bs = [np.average(d, weights=w) for w in Wb]
    zg = zg.ravel(); dg = np.array([AUC(y, zg, sample_weight=w) for w in WA]) - g0b
    print(f'  R3 {nm:10s} theta/a {"/".join(f"{t[1]/t[0]:+.3f}" for t in ths) if len(ks) == 1 else "-":15s} '
          f'dWithin {d.mean():+.5f} [{np.percentile(bs, 2.5):+.5f}, {np.percentile(bs, 97.5):+.5f}]  '
          f'dGlobal {AUC(y, zg) - g0:+.5f} [{np.percentile(dg, 2.5):+.5f}, {np.percentile(dg, 97.5):+.5f}]', flush=True)
log('done')
