#!/usr/bin/env python3
"""What IS the sampler's latent space? Item exposure factors f_i = SVD (k=24) of the impression matrix (all train).
Questions, on train slates (non-repeat candidates):
 (A) Is a slate centred on the user's HISTORY in f-space, and on recent history more than old history?
     cos(f-mean of slate, f-mean of the history items at position p) by p, vs a shuffled-user null.
 (B) Is it centred on the user's static exposure profile (slates of OTHER days)?
 (C) Within-event click AUC on fresh candidates for: user profile e_u (other days' slates), history-mean in f-space,
     last-3-clicks mean in f-space.
"""
import numpy as np, scipy.sparse as sp
from scipy.sparse.linalg import svds
NU, NI = 54456, 50000; rng = np.random.default_rng(0)
T = np.load("data/train.npz"); unit = lambda A: A / (np.linalg.norm(A, axis=-1, keepdims=True) + 1e-9)
key = np.unique(T["r_user"].astype(np.int64) * NI + T["r_item"]); Lu, Li = key // NI, key % NI
M = sp.csr_matrix((np.ones(len(Lu)), (Lu, Li)), shape=(NU, NI)); r = np.asarray(M.sum(1)).ravel(); cc = np.asarray(M.sum(0)).ravel()
_, s, Vt = svds(sp.diags(1 / np.maximum(r, 1) ** .5) @ M @ sp.diags(1 / np.maximum(cc, 1) ** .5), k=24, random_state=0)
o = np.argsort(-s); Fi = unit((Vt[o].T * np.sqrt(s[o]))[:, 1:])          # drop the popularity factor
ordr = np.argsort(T["r_ev"], kind="stable"); cand = T["r_item"][ordr].reshape(-1, 10); yev = T["r_click"][ordr].reshape(-1, 10)
eu = T["e_user"]; ets = T["e_ts"]; nE = len(ets); hoff = T["h_off"]; hl = np.diff(hoff)
day = (ets - ets.min()) // 86400
ev = np.flatnonzero(hl >= 10); ev = rng.choice(ev, 60000, replace=False)
H = np.stack([T["h_item"][hoff[ev + 1] - 1 - p] for p in range(10)], 1)            # p=0 newest
Hs = set(); hk = np.unique(np.repeat(ev, 10).astype(np.int64) * NI + H.ravel())
C = cand[ev]; fresh = ~np.isin(np.repeat(ev, 10).reshape(-1, 10).astype(np.int64) * NI + C, hk)
sl = unit((Fi[C] * fresh[..., None]).sum(1))
perm = rng.permutation(len(ev))
print("(A) cos(slate f-centre, history item at position p) [p=0 newest]  vs other user's slate")
for p in (0, 1, 2, 4, 9):
    a = (sl * Fi[H[:, p]]).sum(1).mean(); b = (sl[perm] * Fi[H[:, p]]).sum(1).mean()
    print(f"   p={p}: {a:.4f}  null {b:.4f}")
# (B) static profile from the user's slates on OTHER days
Pu = np.zeros((NU, 7, 23)); np.add.at(Pu, (np.repeat(eu, 10), np.repeat(day, 10)), Fi[cand].reshape(-1, 23))
tot = Pu.sum(1); prof = unit(tot[eu[ev]] - Pu[eu[ev], day[ev]])
print(f"(B) cos(slate centre, own other-day profile) {(sl * prof).sum(1).mean():.4f}  null {(sl[perm] * prof).sum(1).mean():.4f}")
hm = unit(Fi[H].mean(1)); print(f"    cos(slate centre, history f-mean) {(sl * hm).sum(1).mean():.4f}  null {(sl[perm] * hm).sum(1).mean():.4f}")
# (C) click ranking on fresh candidates
Y = yev[ev]; keep = (Y.max(1) > 0) & ~((~fresh) & (Y == 1)).any(1) & (fresh.sum(1) >= 5)
def win(sc):
    a = np.where(fresh, sc, -1e9)[keep]; t = a[Y[keep] == 1][:, None]; nf = fresh[keep].sum(1)
    return (((a < t).sum(1) - (~fresh[keep]).sum(1) + 0.5 * ((a == t).sum(1) - 1)) / (nf - 1)).mean()
print(f"(C) fresh-candidate click AUC ({keep.sum():,} events): other-day profile {win(np.einsum('bd,bkd->bk', prof, Fi[C])):.4f}"
      f"  history f-mean {win(np.einsum('bd,bkd->bk', hm, Fi[C])):.4f}  last-3 f-mean {win(np.einsum('bd,bkd->bk', unit(Fi[H[:, :3]].mean(1)), Fi[C])):.4f}"
      f"  same-day profile {win(np.einsum('bd,bkd->bk', unit(Pu[eu[ev], day[ev]]), Fi[C])):.4f}")
