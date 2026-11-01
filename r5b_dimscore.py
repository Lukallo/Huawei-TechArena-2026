"""Score real VAL_DAY=4 first events with Rocchio taste on ft vectors projected to D dims (centred, top-D PCs),
with and without unit normalisation: within-event AUC, and global AUC of a simple 11-way softmax plug-in."""
import sys
import numpy as np
from sklearn.metrics import roc_auc_score as AUC
DATA = sys.argv[1]; KS = int(sys.argv[2]); TAG = sys.argv[3] if len(sys.argv) > 3 else "_w0.5s1t0"
DAY, T0 = 86400, 1737331200; c = T0 + 4 * DAY; NU, NI = 54456, 50000
T = np.load(f"{DATA}/train.npz"); E = np.load(f"{DATA}/eval.npz")
unit = lambda A: A / (np.linalg.norm(A, axis=1, keepdims=True) + 1e-9)
o = np.argsort(T["r_ev"], kind="stable"); cand = T["r_item"][o].reshape(-1, 10); yev = T["r_click"][o].reshape(-1, 10)
eu = T["e_user"]; ets = T["e_ts"]; nE = len(ets); h_ev = np.repeat(np.arange(nE), np.diff(T["h_off"]))
hu = np.r_[eu[h_ev], E["e_user"][np.repeat(np.arange(len(E["e_ts"])), np.diff(E["h_off"]))]]
hi = np.r_[T["h_item"], E["h_item"]]; hts = np.r_[T["h_ts"], E["h_ts"]]
m = hts < c; key = np.unique(hu[m].astype(np.int64) * NI + hi[m]); Lu, Li = key // NI, key % NI
pre = np.flatnonzero(ets < c); sk = yev[pre] == 0; su = np.repeat(eu[pre], 10).reshape(-1, 10)[sk]; si = cand[pre][sk]
vev = np.flatnonzero((ets >= c) & (ets < T0 + 7 * DAY)); _, fi = np.unique(eu[vev], return_index=True); vev = vev[fi]
hk = np.unique(h_ev.astype(np.int64) * NI + T["h_item"]); rep = np.isin(vev[:, None].astype(np.int64) * NI + cand[vev], hk)
Y = yev[vev]; hv = Y.max(1) > 0
Vf = np.load(f"{DATA}/ft_c{c}_k{KS}_r0.4_c0.35_e8{TAG}.npz")["V"]; Vc = Vf - Vf.mean(0); W = np.linalg.svd(Vc, full_matrices=False)[2]
ncl = np.bincount(Lu, minlength=NU)[:, None]; nsk = np.bincount(su, minlength=NU)[:, None]
for D in [d for d in (6, 8, 10, 12, 14, 16, 20, 24, 28) if d <= KS]:
    for norm in (True, False):
        V = Vc @ W[:D].T
        V = unit(V) if norm else V / np.sqrt((V ** 2).sum(1).mean())
        Qa = np.zeros((NU, D)); np.add.at(Qa, Lu, V[Li]); Qb = np.zeros((NU, D)); np.add.at(Qb, su, V[si])
        U = Qa / np.maximum(ncl, 1) - 0.8 * (nsk / (nsk + 50)) * Qb / np.maximum(nsk, 1)
        s = np.einsum("bd,bkd->bk", U[eu[vev]], V[cand[vev]])
        sc = s[hv][Y[hv] == 1][:, None]; win = (((s[hv] < sc).sum(1) + 0.5 * ((s[hv] == sc).sum(1) - 1)) / 9).mean()
        print(f"K{KS} D={D:2d} {'unit' if norm else 'raw '}: within {win:.4f}", flush=True)
