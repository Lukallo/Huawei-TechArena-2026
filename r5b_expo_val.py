"""Does the sampler's latent exposure space carry click information? Exposure factors from impressions before the
VAL_DAY=4 cutoff (user and item sides, k=24). Tests on the val first events (label-safe, eval-available):
(1) ridge of user has-click on user exposure factors (2-fold by user); (2) within-event: does the candidate's
exposure affinity e_u . f_i rank the click (AUC within events), real vs twin."""
import sys
import numpy as np, scipy.sparse as sp
from scipy.sparse.linalg import svds
from sklearn.metrics import roc_auc_score as AUC
DATA = sys.argv[1]; NU, NI = 54456, 50000; DAY, T0 = 86400, 1737331200; c = T0 + 4 * DAY
T = np.load(f"{DATA}/train.npz"); rts = T["e_ts"][T["r_ev"]]
m = (T["r_ts"] if "r_ts" in T else rts) < c
key = np.unique(T["r_user"][m].astype(np.int64) * NI + T["r_item"][m]); Lu, Li = key // NI, key % NI
M = sp.csr_matrix((np.ones(len(Lu)), (Lu, Li)), shape=(NU, NI)); r = np.asarray(M.sum(1)).ravel(); cc = np.asarray(M.sum(0)).ravel()
Mn = sp.diags(1 / np.maximum(r, 1) ** 0.5) @ M @ sp.diags(1 / np.maximum(cc, 1) ** 0.5)
U_, s, Vt = svds(Mn, k=24, random_state=0); Fu = U_ * np.sqrt(s); Fi = Vt.T * np.sqrt(s)
o = np.argsort(T["r_ev"], kind="stable"); cand = T["r_item"][o].reshape(-1, 10); yev = T["r_click"][o].reshape(-1, 10)
eu = T["e_user"]; ets = T["e_ts"]
vev = np.flatnonzero((ets >= c) & (ets < T0 + 7 * DAY)); _, fi = np.unique(eu[vev], return_index=True); vev = vev[fi]
Y = yev[vev]; hv = Y.max(1) > 0; uu = eu[vev]; okU = r[uu] >= 20
# (1) has-click from exposure factors (ridge, 2-fold) vs from past has-click rate
pre = np.flatnonzero(ets < c); hp = yev[pre].max(1) > 0
nh = np.bincount(eu[pre], weights=hp, minlength=NU); ne = np.bincount(eu[pre], minlength=NU)
past = (nh + 0.63 * 3) / (ne + 3)
X = np.c_[Fu[uu] / (np.linalg.norm(Fu[uu], axis=1, keepdims=True) + 1e-9), np.ones(len(uu))]
fold = uu % 2; pr = np.zeros(len(uu))
for f in (0, 1):
    a = (fold != f) & okU; w = np.linalg.solve(X[a].T @ X[a] + 1.0 * np.eye(X.shape[1]), X[a].T @ hv[a]); pr[fold == f] = X[fold == f] @ w
print(f"{DATA:16s} has-click AUC (users >=20 imps, n={okU.sum():,}): exposure-factor ridge {AUC(hv[okU], pr[okU]):.4f}  past rate {AUC(hv[okU], past[uu][okU]):.4f}")
# (2) within-event exposure affinity
s_ = np.einsum("bd,bkd->bk", Fu[uu], Fi[cand[vev]]); sel = hv & okU
sc = s_[sel][Y[sel] == 1][:, None]; win = (((s_[sel] < sc).sum(1) + 0.5 * ((s_[sel] == sc).sum(1) - 1)) / 9).mean()
print(f"{'':16s} within-event AUC of exposure affinity {win:.4f}")
# (3) only candidates never shown to this user before c, events whose click is such a candidate
seen = np.isin(uu[:, None].astype(np.int64) * NI + cand[vev], key)
s2 = np.where(seen, -1e9, s_); keep = sel & ~(seen & (Y == 1)).any(1) & ((~seen).sum(1) >= 5)
sc = s2[keep][Y[keep] == 1][:, None]; nf = (~seen[keep]).sum(1)
win = (((s2[keep] < sc).sum(1) - seen[keep].sum(1) + 0.5 * ((s2[keep] == sc).sum(1) - 1)) / (nf - 1)).mean()
print(f"{'':16s} fresh candidates only (n ev {keep.sum():,}): within-event AUC of exposure affinity {win:.4f}")
# Rocchio taste (ft k14 sphere) on same fresh set, and the combination
unit = lambda A: A / (np.linalg.norm(A, axis=1, keepdims=True) + 1e-9)
Vf = np.load(f"{DATA}/ft_c{c}_k14_r0.4_c0.35_e8.npz")["V"]; Vc = Vf - Vf.mean(0); V = unit(Vc @ np.linalg.svd(Vc, full_matrices=False)[2][:8].T)
E = np.load(f"{DATA}/eval.npz"); h_ev = np.repeat(np.arange(len(ets)), np.diff(T["h_off"]))
hu = np.r_[eu[h_ev], E["e_user"][np.repeat(np.arange(len(E["e_ts"])), np.diff(E["h_off"]))]]
hi = np.r_[T["h_item"], E["h_item"]]; hts = np.r_[T["h_ts"], E["h_ts"]]
mm = hts < c; k2 = np.unique(hu[mm].astype(np.int64) * NI + hi[mm]); Q = np.zeros((NU, 8)); np.add.at(Q, k2 // NI, V[k2 % NI])
t_ = np.einsum("bd,bkd->bk", unit(Q)[uu], V[cand[vev]])
zs = lambda a: (a - a[~seen].mean()) / a[~seen].std()
for lam in (0, 0.1, 0.2, 0.4):
    comb = np.where(seen, -1e9, zs(t_) + lam * zs(s_))
    sc = comb[keep][Y[keep] == 1][:, None]
    win = (((comb[keep] < sc).sum(1) - seen[keep].sum(1) + 0.5 * ((comb[keep] == sc).sum(1) - 1)) / (nf - 1)).mean()
    print(f"{'':16s}   taste + {lam} x exposure affinity: within {win:.4f}")
# (4) which exposure factors carry it? (svds order is ascending; sort by s)
oo = np.argsort(-s)
for lo, hi_ in ((0, 1), (0, 2), (1, 24), (2, 24), (4, 24), (8, 24), (12, 24)):
    idx = oo[lo:hi_]; sx = np.einsum("bd,bkd->bk", Fu[uu][:, idx], Fi[cand[vev]][:, :, idx])
    a = np.where(seen, -1e9, sx); sc = a[keep][Y[keep] == 1][:, None]
    w1 = (((a[keep] < sc).sum(1) - seen[keep].sum(1) + 0.5 * ((a[keep] == sc).sum(1) - 1)) / (nf - 1)).mean()
    comb = np.where(seen, -1e9, zs(t_) + 0.2 * zs(sx)); sc = comb[keep][Y[keep] == 1][:, None]
    w2 = (((comb[keep] < sc).sum(1) - seen[keep].sum(1) + 0.5 * ((comb[keep] == sc).sum(1) - 1)) / (nf - 1)).mean()
    print(f"{'':16s}   factors {lo}-{hi_}: alone {w1:.4f}  taste+0.2x {w2:.4f}")
