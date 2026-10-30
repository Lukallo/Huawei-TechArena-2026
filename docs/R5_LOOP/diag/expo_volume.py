# Discoverer round 3, part d: how does the exposure signal scale with the user's impression volume?
# Training rows for the GBDT are built at cutoffs 1-3 (val) / 1-6 (final) and eval sits at day 7, so the exposure
# feature is much noisier in training than at prediction time. For each cutoff c = 1..6: first events in [c, c+1 day),
# fresh rows, within-event AUC of skip-mean cos, plus the same events at c = 6 with e_u from only the last d days.
import time, numpy as np, scipy.sparse as sp
from scipy.sparse.linalg import svds
t0 = time.time(); T0, DAY = 1737331200, 86400; NU, NI = 54456, 50000; F32 = np.float32
unit = lambda A: A / (np.linalg.norm(A, axis=-1, keepdims=True) + 1e-9)
T = np.load('data/train.npz'); rev = T['r_ev']; ets = T['e_ts']; eu = T['e_user'].astype(np.int64)
o2 = np.argsort(rev, kind='stable'); cand = T['r_item'][o2].reshape(-1, 10).astype(np.int64); yev = T['r_click'][o2].reshape(-1, 10).astype(bool)
Iu_all = np.repeat(eu, 10); Ii_all = cand.ravel(); Iy_all = yev.ravel(); Its = np.repeat(ets, 10)
nh = np.diff(T['h_off'])


def run(c, lo=None, tag=''):
    m = Its < c
    Iu, Ii, Iy = Iu_all[m], Ii_all[m], Iy_all[m]
    key = np.unique(Iu * NI + Ii); M = sp.csr_matrix((np.ones(len(key), F32), (key // NI, key % NI)), shape=(NU, NI))
    r = np.asarray(M.sum(1)).ravel(); cc = np.asarray(M.sum(0)).ravel()
    _, s, Vt = svds((sp.diags(1 / np.maximum(r, 1) ** .5) @ M @ sp.diags(1 / np.maximum(cc, 1) ** .5)).astype(np.float64), k=24, random_state=0)
    o = np.argsort(-s); G = unit(unit(Vt[o].T * np.sqrt(s[o]))[:, 1:]).astype(F32)
    sel = ~Iy if lo is None else (~Iy) & (Its[m] >= lo)
    P = np.zeros((NU, G.shape[1])); np.add.at(P, Iu[sel], G[Ii[sel]]); n = np.bincount(Iu[sel], minlength=NU); P = unit(P)
    vev = np.flatnonzero((ets >= c) & (ets < c + DAY)); vev = vev[np.unique(eu[vev], return_index=True)[1]]
    U_ = eu[vev]; Cv = cand[vev]; Yv = yev[vev]
    hk = np.unique(Iu[Iy] * NI + Ii[Iy]); fresh = ~np.isin(U_[:, None] * NI + Cv, hk)
    x = np.einsum('bd,bkd->bk', P[U_], G[Cv]); res = []
    for a, b in ((1, 20), (20, 60), (60, 120), (120, 10 ** 6), (1, 10 ** 6)):
        Mk = fresh & ((n[U_] >= a) & (n[U_] < b))[:, None]
        ok = ((Yv & Mk).sum(1) == 1) & ((Mk & ~Yv).sum(1) > 0)
        s_, y, mm = x[ok], Yv[ok], Mk[ok]; sc = s_[y & mm][:, None]; neg = mm & ~y
        w = ((((s_ < sc) & neg).sum(1) + 0.5 * ((s_ == sc) & neg).sum(1)) / neg.sum(1)).mean() if ok.sum() > 300 else np.nan
        res.append(f'{w:.4f}({ok.sum()})')
    print(f'cutoff day {int((c - T0) / DAY)}{tag}: median skips/user {np.median(n[U_]):.0f} | within by skips 1-19, 20-59, 60-119, 120+, all: '
          + ' '.join(res) + f'  [{time.time()-t0:.0f}s]', flush=True)


for d in range(1, 7):
    run(T0 + d * DAY)
for d in (1, 3):
    run(T0 + 6 * DAY, lo=T0 + (6 - d) * DAY, tag=f' (e_u from last {d} day(s) only)')
