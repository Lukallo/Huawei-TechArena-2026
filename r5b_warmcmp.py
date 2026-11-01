"""Is a warm-up click as informative about taste as a train-window click? Users with >=N clicks of each kind;
taste = mean of N random clicks of one kind (ft k14 sphere vectors); within-event AUC on the VAL_DAY=4 first event.
Real vs twin (in the twin both kinds come from the same generator)."""
import sys
import numpy as np
DATA = sys.argv[1]; N = int(sys.argv[2]) if len(sys.argv) > 2 else 4
DAY, T0 = 86400, 1737331200; c = T0 + 4 * DAY; NU, NI = 54456, 50000; rng = np.random.default_rng(0)
T = np.load(f"{DATA}/train.npz"); E = np.load(f"{DATA}/eval.npz")
unit = lambda A: A / (np.linalg.norm(A, axis=1, keepdims=True) + 1e-9)
Vf = np.load(f"{DATA}/ft_c{c}_k14_r0.4_c0.35_e8.npz")["V"]; Vc = Vf - Vf.mean(0); V = unit(Vc @ np.linalg.svd(Vc, full_matrices=False)[2][:8].T)
o = np.argsort(T["r_ev"], kind="stable"); cand = T["r_item"][o].reshape(-1, 10); yev = T["r_click"][o].reshape(-1, 10)
eu = T["e_user"]; ets = T["e_ts"]; nE = len(ets); h_ev = np.repeat(np.arange(nE), np.diff(T["h_off"]))
hu = np.r_[eu[h_ev], E["e_user"][np.repeat(np.arange(len(E["e_ts"])), np.diff(E["h_off"]))]]
hi = np.r_[T["h_item"], E["h_item"]]; hts = np.r_[T["h_ts"], E["h_ts"]]
key = np.unique((hu.astype(np.int64) * NI + hi) * 2 ** 21 + (hts - hts.min()) // 60)
Lu = (key // 2 ** 21) // NI; Li = (key // 2 ** 21) % NI; Lt = (key % 2 ** 21) * 60 + hts.min()
warm = Lt < T0; trw = (Lt >= T0) & (Lt < c)
vev = np.flatnonzero((ets >= c) & (ets < T0 + 7 * DAY)); _, fi = np.unique(eu[vev], return_index=True); vev = vev[fi]
vev = vev[yev[vev].max(1) > 0]
hk = np.unique(h_ev.astype(np.int64) * NI + T["h_item"]); rep = np.isin(vev[:, None].astype(np.int64) * NI + cand[vev], hk)
nw = np.bincount(Lu[warm], minlength=NU); nt = np.bincount(Lu[trw], minlength=NU)
ok = (nw[eu[vev]] >= N) & (nt[eu[vev]] >= N); vv = vev[ok]
def taste(mask):
    idx = np.flatnonzero(mask); idx = idx[rng.permutation(len(idx))]; idx = idx[np.argsort(Lu[idx], kind="stable")]
    st = np.searchsorted(Lu[idx], np.arange(NU)); Q = np.zeros((NU, 8))
    for k in range(N):
        pos = st + k; good = (pos < len(idx)); good[good] = Lu[idx[pos[good]]] == np.arange(NU)[good]
        Q[good] += V[Li[idx[pos[good]]]]
    return Q
def within(Q):
    s = np.einsum("bd,bkd->bk", Q[eu[vv]], V[cand[vv]]); s = np.where(rep[ok], -9, s)  # ignore repeats: rank non-repeat click only
    yy = yev[vv]; keep = ~(rep[ok] & (yy == 1)).any(1); s, yy = s[keep], yy[keep]
    sc = s[yy == 1][:, None]; return (((s < sc).sum(1) + 0.5 * ((s == sc).sum(1) - 1)) / 9).mean(), keep.sum()
w, n1 = within(taste(warm)); t, _ = within(taste(trw)); b, _ = within(taste(warm) + taste(trw))
print(f"{DATA:18s} N={N} events {n1:,}: warm-only {w:.4f}  train-only {t:.4f}  both {b:.4f}")
