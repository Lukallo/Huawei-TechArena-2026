"""Exposure profile estimators on VAL_DAY=4 fresh candidates (real vs twin). f = exposure item factors from the
pre-cutoff impression matrix (k=24, popularity factor dropped, unit). Profiles:
  svd   : the SVD user factor
  all   : mean f over the user's pre-cutoff impressions
  skips : mean f over impressions that were NOT clicked and are not in the user's click log (pure sampler evidence)
Reports fresh-candidate within-event AUC alone and added to Rocchio taste (z-scored, weight 0.2/0.4)."""
import sys
import numpy as np, scipy.sparse as sp
from scipy.sparse.linalg import svds
DATA = sys.argv[1]; NU, NI = 54456, 50000; DAY, T0 = 86400, 1737331200; c = T0 + 4 * DAY
T = np.load(f"{DATA}/train.npz"); E = np.load(f"{DATA}/eval.npz"); unit = lambda A: A / (np.linalg.norm(A, axis=-1, keepdims=True) + 1e-9)
rts = T["e_ts"][T["r_ev"]]; m = rts < c
key = np.unique(T["r_user"][m].astype(np.int64) * NI + T["r_item"][m]); Lu, Li = key // NI, key % NI
M = sp.csr_matrix((np.ones(len(Lu)), (Lu, Li)), shape=(NU, NI)); r = np.asarray(M.sum(1)).ravel(); cc = np.asarray(M.sum(0)).ravel()
U_, s, Vt = svds(sp.diags(1 / np.maximum(r, 1) ** .5) @ M @ sp.diags(1 / np.maximum(cc, 1) ** .5), k=24, random_state=0)
o = np.argsort(-s); Fi = unit((Vt[o].T * np.sqrt(s[o]))[:, 1:]); Fsvd = (U_[:, o] * np.sqrt(s[o]))[:, 1:]
eu = T["e_user"]; ets = T["e_ts"]; nE = len(ets); h_ev = np.repeat(np.arange(nE), np.diff(T["h_off"]))
hu = np.r_[eu[h_ev], E["e_user"][np.repeat(np.arange(len(E["e_ts"])), np.diff(E["h_off"]))]]
hi = np.r_[T["h_item"], E["h_item"]]; hts = np.r_[T["h_ts"], E["h_ts"]]
mm = hts < c; ck = np.unique(hu[mm].astype(np.int64) * NI + hi[mm])        # click log before c (user*NI+item)
ru, ri, ry = T["r_user"][m].astype(np.int64), T["r_item"][m], T["r_click"][m]
P_all = np.zeros((NU, 23)); np.add.at(P_all, ru, Fi[ri])
pure = (ry == 0) & ~np.isin(ru * NI + ri, ck)
P_sk = np.zeros((NU, 23)); np.add.at(P_sk, ru[pure], Fi[ri[pure]])
o2 = np.argsort(T["r_ev"], kind="stable"); cand = T["r_item"][o2].reshape(-1, 10); yev = T["r_click"][o2].reshape(-1, 10)
vev = np.flatnonzero((ets >= c) & (ets < T0 + 7 * DAY)); _, fi = np.unique(eu[vev], return_index=True); vev = vev[fi]
uu = eu[vev].astype(np.int64); C = cand[vev]; Y = yev[vev]
seen = np.isin(uu[:, None] * NI + C, key); fresh = ~seen
keep = (Y.max(1) > 0) & ~(seen & (Y == 1)).any(1) & (fresh.sum(1) >= 5) & (r[uu] >= 20)
Vf = np.load(f"{DATA}/ft_c{c}_k14_r0.4_c0.35_e8.npz")["V"]; Vc = Vf - Vf.mean(0); V = unit(Vc @ np.linalg.svd(Vc, full_matrices=False)[2][:8].T)
Q = np.zeros((NU, 8)); np.add.at(Q, ck // NI, V[ck % NI]); t_ = np.einsum("bd,bkd->bk", unit(Q)[uu], V[C])
def win(sc):
    a = np.where(fresh, sc, -1e9)[keep]; t = a[Y[keep] == 1][:, None]; nf = fresh[keep].sum(1)
    return (((a < t).sum(1) - seen[keep].sum(1) + 0.5 * ((a == t).sum(1) - 1)) / (nf - 1)).mean()
zs = lambda a: (a - a[fresh].mean()) / a[fresh].std()
print(f"{DATA}: events {keep.sum():,}  taste alone {win(t_):.4f}")
for nm, Pu in (("svd", Fsvd), ("all", P_all), ("skips", P_sk)):
    e = np.einsum("bd,bkd->bk", unit(Pu)[uu], Fi[C])
    print(f"   {nm:6s} alone {win(e):.4f}  taste+0.2 {win(zs(t_) + 0.2 * zs(e)):.4f}  +0.4 {win(zs(t_) + 0.4 * zs(e)):.4f}  +0.6 {win(zs(t_) + 0.6 * zs(e)):.4f}")
