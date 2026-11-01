# Discoverer round 3, part b. VAL_DAY=4 first events, same frame as expo_r3.py.
#  7 sampler model: logistic shown-vs-popularity-random on per-factor products (learned sampler metric A_s), scored
#    as a click feature, vs plain cos. Does choice use the sampler's own metric?
#  8 per-user exposure sensitivity: split-half reliability of the user's past "exposure pull" (clicked minus slate
#    mean of cos), and its value as an interaction on validation
#  9 repeat rows: does exposure separate clicked from skipped repeats?
import time, numpy as np, scipy.sparse as sp
from scipy.sparse.linalg import svds
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score as AUC
t0 = time.time(); T0, DAY = 1737331200, 86400; C = T0 + 4 * DAY; NU, NI = 54456, 50000; F32 = np.float32
unit = lambda A: A / (np.linalg.norm(A, axis=-1, keepdims=True) + 1e-9)
T = np.load('data/train.npz'); E = np.load('data/eval.npz')
rev = T['r_ev']; ets = T['e_ts']; eu = T['e_user'].astype(np.int64); nE = len(ets)
o2 = np.argsort(rev, kind='stable'); cand = T['r_item'][o2].reshape(-1, 10).astype(np.int64); yev = T['r_click'][o2].reshape(-1, 10).astype(bool)
h_ev = np.repeat(np.arange(nE), np.diff(T['h_off']))
hu = np.r_[eu[h_ev], E['e_user'][np.repeat(np.arange(len(E['e_ts'])), np.diff(E['h_off']))]].astype(np.int64)
hi = np.r_[T['h_item'], E['h_item']].astype(np.int64); hts = np.r_[T['h_ts'], E['h_ts']]
ck = np.unique(hu[hts < C] * NI + hi[hts < C]); cku, cki = ck // NI, ck % NI
del h_ev
pe = np.flatnonzero(ets < C); Iu = np.repeat(eu[pe], 10); Ii = cand[pe].ravel(); Iy = yev[pe].ravel(); Iev = np.repeat(pe, 10)
key = np.unique(Iu * NI + Ii); M = sp.csr_matrix((np.ones(len(key), F32), (key // NI, key % NI)), shape=(NU, NI))
r = np.asarray(M.sum(1)).ravel(); c = np.asarray(M.sum(0)).ravel()
_, s, Vt = svds((sp.diags(1 / np.maximum(r, 1) ** .5) @ M @ sp.diags(1 / np.maximum(c, 1) ** .5)).astype(np.float64), k=24, random_state=0)
o = np.argsort(-s); G = unit(unit(Vt[o].T * np.sqrt(s[o]))[:, 1:]).astype(F32); D = G.shape[1]


def umean(m):
    P = np.zeros((NU, D)); np.add.at(P, Iu[m], G[Ii[m]]); return unit(P).astype(F32)


Es = umean(~Iy)
vev = np.flatnonzero(ets >= C); vev = vev[np.unique(eu[vev], return_index=True)[1]]
U_ = eu[vev]; Cv = cand[vev]; Yv = yev[vev]
fresh = ~np.isin(U_[:, None] * NI + Cv, ck); nimp = np.bincount(Iu, minlength=NU); ncl = np.bincount(cku, minlength=NU)
okev = (nimp[U_] >= 30) & (ncl[U_] >= 3); M0 = fresh & okev[:, None]


def within(S, Mk=M0, ev=None):
    ok = ((Yv & Mk).sum(1) == 1) & ((Mk & ~Yv).sum(1) > 0)
    if ev is not None: ok &= ev
    s_, y, m = S[ok], Yv[ok], Mk[ok]; sc = s_[y & m][:, None]; neg = m & ~y
    return ((((s_ < sc) & neg).sum(1) + 0.5 * ((s_ == sc) & neg).sum(1)) / neg.sum(1)).mean()


xs = np.einsum('bd,bkd->bk', Es[U_], G[Cv]); print(f'skip-mean cos within {within(xs):.4f} [{time.time()-t0:.0f}s]', flush=True)

# 7 sampler metric. e_u from even pre-cutoff events, fit on odd events' shown items vs popularity draws
rng = np.random.default_rng(0)
Ee = umean((~Iy) & (Iev % 2 == 0))
odd = np.flatnonzero((Iev % 2 == 1) & (nimp[Iu] >= 30)); smp = rng.choice(odd, 80000, replace=False)
pop = np.bincount(Ii, minlength=NI).astype(np.float64); pop /= pop.sum(); rnd = rng.choice(NI, 80000, p=pop)
uu = np.r_[Iu[smp], Iu[smp]]; ii = np.r_[Ii[smp], rnd]; yy = np.r_[np.ones(80000), np.zeros(80000)]
Xd = Ee[uu] * G[ii]
Xf = (Ee[uu][:, :, None] * G[ii][:, None, :]).reshape(len(uu), -1)
lr_d = LogisticRegression(C=1.0, max_iter=500).fit(Xd, yy); lr_f = LogisticRegression(C=1.0, max_iter=300).fit(Xf, yy)
print(f'  sampler fit AUC (train): cos {AUC(yy, Xd.sum(1)):.4f}  diag {AUC(yy, lr_d.decision_function(Xd)):.4f}  full {AUC(yy, lr_f.decision_function(Xf)):.4f}')
wd = lr_d.coef_[0]; print('  sampler diag weights by factor:', np.round(wd, 1).tolist())
try:
    A = np.load('data/r5b_bilin_A.npy'); print('  click bilinear A diag (r5b_bilin, its own basis):', np.round(np.diag(A)[1:], 1).tolist())
except Exception as e:
    print('  no A', e)
del Xf
sd = np.einsum('bkd,d->bk', Es[U_][:, None, :] * G[Cv], wd)
Wf = lr_f.coef_[0].reshape(D, D); sf = np.einsum('bd,de,bke->bk', Es[U_], Wf, G[Cv])
print(f'  click within: cos {within(xs):.4f}  sampler-diag score {within(sd):.4f}  sampler-full score {within(sf):.4f}  [{time.time()-t0:.0f}s]', flush=True)

# taste for combinations
Vf = np.load(f'data/ft_c{C}_k14_r0.4_c0.35_e8.npz')['V']; Vc = Vf - Vf.mean(0); V = unit(Vc @ np.linalg.svd(Vc, full_matrices=False)[2][:8].T)
Q = np.zeros((NU, 8)); np.add.at(Q, cku, V[cki]); sm = ~Iy; Qb = np.zeros((NU, 8)); np.add.at(Qb, Iu[sm], V[Ii[sm]]); nsk = np.bincount(Iu[sm], minlength=NU)
Uq = Q / np.maximum(ncl, 1)[:, None] - 0.8 * (nsk / (nsk + 50))[:, None] * Qb / np.maximum(nsk, 1)[:, None]
ta = np.einsum('bd,bkd->bk', Uq[U_], V[Cv])
half = (U_ * 2654435761 % 1000003) % 2 == 0
z = lambda x: (x - x[M0].mean()) / x[M0].std()


def cf(base, extra, name):
    ws = np.linspace(-0.5, 1.5, 41)
    w0 = ws[np.argmax([within(base + w * extra, ev=half) for w in ws])]; w1 = ws[np.argmax([within(base + w * extra, ev=~half) for w in ws])]
    rr = 0.5 * (within(base + w0 * extra, ev=~half) + within(base + w1 * extra, ev=half)); print(f'  {name:46s} within {rr:.4f} (w {w0:+.2f}/{w1:+.2f})', flush=True); return rr


print(f'  taste-only within {within(ta):.4f}')
cf(z(ta), z(xs), 'taste + w cos')
cf(z(ta), z(sd), 'taste + w sampler-diag')
cf(z(ta), z(sf), 'taste + w sampler-full')
cf(z(ta) + 0.2 * z(xs), z(ta) * z(xs), 'taste + .2 cos + w taste*cos (interaction)')

# 8 per-user exposure pull from pre-cutoff events with a non-repeat click
pc = pe[yev[pe].any(1)]; Cp = cand[pc]; up = eu[pc]
xp = np.einsum('bd,bkd->bk', Es[up], G[Cp]); pull = xp[np.arange(len(pc)), yev[pc].argmax(1)] - xp.mean(1)
par = np.arange(len(pc)) % 2
n0 = np.bincount(up[par == 0], minlength=NU); n1 = np.bincount(up[par == 1], minlength=NU)
m0 = np.bincount(up[par == 0], pull[par == 0], NU) / np.maximum(n0, 1); m1 = np.bincount(up[par == 1], pull[par == 1], NU) / np.maximum(n1, 1)
for k in (3, 6, 10):
    ok = (n0 >= k) & (n1 >= k)
    print(f'  [8] split-half corr of user exposure pull (>= {k} clicks per half, {ok.sum():,} users): {np.corrcoef(m0[ok], m1[ok])[0, 1]:+.3f}')
# null: shuffle pull across events within the same day (keeps slate structure, breaks user identity)
pn = rng.permutation(pull); a0 = np.bincount(up[par == 0], pn[par == 0], NU) / np.maximum(n0, 1); a1 = np.bincount(up[par == 1], pn[par == 1], NU) / np.maximum(n1, 1)
ok = (n0 >= 6) & (n1 >= 6); print(f'      null (pull shuffled across users): {np.corrcoef(a0[ok], a1[ok])[0, 1]:+.3f}')
npu = n0 + n1; pu = (np.bincount(up, pull, NU) / np.maximum(npu, 1)) * (npu / (npu + 10))   # shrunk
pz = pu[U_][:, None] * np.ones((1, 10)); pz = (pz - pz[M0].mean()) / pz[M0].std()
cf(z(ta) + 0.2 * z(xs), z(xs) * pz, 'taste + .2 cos + w cos*user_pull')
# 9 repeat rows
MR = (~fresh) & okev[:, None]
print(f'  [9] repeat rows {MR.sum():,} CTR {Yv[MR].mean():.3f}: global AUC cos {AUC(Yv[MR], xs[MR]):.4f} taste {AUC(Yv[MR], ta[MR]):.4f}; '
      f'fresh rows: cos {AUC(Yv[M0], xs[M0]):.4f} taste {AUC(Yv[M0], ta[M0]):.4f}')
print(f'done [{time.time()-t0:.0f}s]')
