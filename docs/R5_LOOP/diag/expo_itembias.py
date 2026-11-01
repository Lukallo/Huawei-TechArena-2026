# Discoverer round 3, part f: is item click quality (pre-cutoff CTR) confounded by exposure match?
# An item shown mostly to users in its exposure region collects the exposure bonus; raw item CTR mixes that with
# the item's own quality. Debiased CTR: per item, (clicks + a*m) / (sum_j exp(g_ij) * base + a), with g = lam*hinge(cos).
# Within-event and global AUC on VAL_DAY=4 first events (fresh rows), and the combination with exposure cos.
import time, numpy as np, scipy.sparse as sp
from scipy.sparse.linalg import svds
from sklearn.metrics import roc_auc_score as AUC
t0 = time.time(); T0, DAY = 1737331200, 86400; C = T0 + 4 * DAY; NU, NI = 54456, 50000; F32 = np.float32
unit = lambda A: A / (np.linalg.norm(A, axis=-1, keepdims=True) + 1e-9)
T = np.load('data/train.npz'); rev = T['r_ev']; ets = T['e_ts']; eu = T['e_user'].astype(np.int64)
o2 = np.argsort(rev, kind='stable'); cand = T['r_item'][o2].reshape(-1, 10).astype(np.int64); yev = T['r_click'][o2].reshape(-1, 10).astype(bool)
pe = np.flatnonzero(ets < C); Iu = np.repeat(eu[pe], 10); Ii = cand[pe].ravel(); Iy = yev[pe].ravel()
key = np.unique(Iu * NI + Ii); M = sp.csr_matrix((np.ones(len(key), F32), (key // NI, key % NI)), shape=(NU, NI))
r = np.asarray(M.sum(1)).ravel(); c = np.asarray(M.sum(0)).ravel()
_, s, Vt = svds((sp.diags(1 / np.maximum(r, 1) ** .5) @ M @ sp.diags(1 / np.maximum(c, 1) ** .5)).astype(np.float64), k=24, random_state=0)
o = np.argsort(-s); G = unit(unit(Vt[o].T * np.sqrt(s[o]))[:, 1:]).astype(F32)
P = np.zeros((NU, G.shape[1])); np.add.at(P, Iu[~Iy], G[Ii[~Iy]]); Es = unit(P).astype(F32)
xI = (Es[Iu] * G[Ii]).sum(1); q40 = np.quantile(xI, 0.4)
vev = np.flatnonzero(ets >= C); vev = vev[np.unique(eu[vev], return_index=True)[1]]
U_ = eu[vev]; Cv = cand[vev]; Yv = yev[vev]
hk = np.unique(Iu[Iy] * NI + Ii[Iy]); fresh = ~np.isin(U_[:, None] * NI + Cv, hk)
xs = np.einsum('bd,bkd->bk', Es[U_], G[Cv])


def within(S, Mk=fresh):
    ok = ((Yv & Mk).sum(1) == 1) & ((Mk & ~Yv).sum(1) > 0)
    s_, y, m = S[ok], Yv[ok], Mk[ok]; sc = s_[y & m][:, None]; neg = m & ~y
    return ((((s_ < sc) & neg).sum(1) + 0.5 * ((s_ == sc) & neg).sum(1)) / neg.sum(1)).mean()


nimp = np.bincount(Ii, minlength=NI).astype(float); ncl = np.bincount(Ii[Iy], minlength=NI).astype(float); base = ncl.sum() / nimp.sum()
z = lambda x: (x - x[fresh].mean()) / x[fresh].std()
for lam in (0.0, 0.5, 1.0, 2.0, 4.0):
    ex = np.bincount(Ii, np.exp(lam * np.maximum(0, xI - q40)), NI)        # expected clicks (in base units) given exposure
    q = np.log((ncl + 20 * base) / (ex * base + 20 * base) + 1e-12) if lam else np.log((ncl + 20 * base) / (nimp * base + 20 * base))
    sc = q[Cv]
    print(f'lam {lam:3.1f}: item-quality within {within(sc):.4f} global(fresh) {AUC(Yv[fresh], sc[fresh]):.4f} | '
          f'+exposure: within {max(within(z(sc) + w * z(xs)) for w in (0.1, 0.2, 0.3, 0.5)):.4f}  [{time.time()-t0:.0f}s]', flush=True)
print(f'corr(item mean exposure-cos of its audience, raw log CTR) {np.corrcoef(np.bincount(Ii, xI, NI)[nimp > 50] / nimp[nimp > 50], np.log((ncl + 1) / (nimp + 1))[nimp > 50])[0, 1]:+.3f}')
