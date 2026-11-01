# Discoverer round 3, part e: item exposure factors f_i from ALL train impressions (label-free; other users' later
# slates) while the user profile e_u stays strictly pre-cutoff. Leak control: 2-fold, the SVD for fold A drops every
# post-cutoff impression row of fold-A users, so no user's own later slates touch their score.
# Within-event AUC of skip-mean cos on fresh rows of the first events after cutoff c (c = day 1 and day 4).
import time, numpy as np, scipy.sparse as sp
from scipy.sparse.linalg import svds
t0 = time.time(); T0, DAY = 1737331200, 86400; NU, NI = 54456, 50000; F32 = np.float32
unit = lambda A: A / (np.linalg.norm(A, axis=-1, keepdims=True) + 1e-9)
T = np.load('data/train.npz'); rev = T['r_ev']; ets = T['e_ts']; eu = T['e_user'].astype(np.int64)
o2 = np.argsort(rev, kind='stable'); cand = T['r_item'][o2].reshape(-1, 10).astype(np.int64); yev = T['r_click'][o2].reshape(-1, 10).astype(bool)
Iu = np.repeat(eu, 10); Ii = cand.ravel(); Iy = yev.ravel(); Its = np.repeat(ets, 10)
fold = (np.arange(NU) * 2654435761 % 1000003) % 2


def svd(m):
    key = np.unique(Iu[m] * NI + Ii[m]); M = sp.csr_matrix((np.ones(len(key), F32), (key // NI, key % NI)), shape=(NU, NI))
    r = np.asarray(M.sum(1)).ravel(); cc = np.asarray(M.sum(0)).ravel()
    _, s, Vt = svds((sp.diags(1 / np.maximum(r, 1) ** .5) @ M @ sp.diags(1 / np.maximum(cc, 1) ** .5)).astype(np.float64), k=24, random_state=0)
    o = np.argsort(-s); return unit(unit(Vt[o].T * np.sqrt(s[o]))[:, 1:]).astype(F32)


for day in (1, 4):
    c = T0 + day * DAY; pre = Its < c
    vev = np.flatnonzero((ets >= c) & (ets < c + DAY)); vev = vev[np.unique(eu[vev], return_index=True)[1]]
    U_ = eu[vev]; Cv = cand[vev]; Yv = yev[vev]
    hk = np.unique(Iu[pre & Iy] * NI + Ii[pre & Iy]); fresh = ~np.isin(U_[:, None] * NI + Cv, hk)

    def within(G, Mk):
        sk = pre & ~Iy; P = np.zeros((NU, G.shape[1])); np.add.at(P, Iu[sk], G[Ii[sk]]); P = unit(P)
        x = np.einsum('bd,bkd->bk', P[U_], G[Cv])
        ok = ((Yv & Mk).sum(1) == 1) & ((Mk & ~Yv).sum(1) > 0); s_, y, mm = x[ok], Yv[ok], Mk[ok]; sc = s_[y & mm][:, None]; neg = mm & ~y
        return ((((s_ < sc) & neg).sum(1) + 0.5 * ((s_ == sc) & neg).sum(1)) / neg.sum(1)).mean()

    Mf = [fresh & (fold[U_] == f)[:, None] for f in (0, 1)]
    Gp = svd(pre); Ga = svd(np.ones(len(Iu), bool))
    a = np.mean([within(Gp, m) for m in Mf]); b = np.mean([within(Ga, m) for m in Mf])
    cl = np.mean([within(svd(pre | (fold[Iu] != f)), Mf[f]) for f in (0, 1)])   # fold-f users' later rows excluded
    print(f'day {day}: f_i pre-cutoff {a:.4f} | all days {b:.4f} | all days excl. own later slates (2-fold) {cl:.4f}  [{time.time()-t0:.0f}s]', flush=True)
