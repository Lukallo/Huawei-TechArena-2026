# Kill check 1: are warm users' taste directions multimodal (archetypes) or isotropic on S^7?
import sys, numpy as np
from scipy.stats import kurtosis
from sklearn.cluster import MiniBatchKMeans
D = sys.argv[1]; V = np.load(f"{D}/sphfit_c1737936000_k24_r172.npy").astype(np.float64)  # (50000, 8) unit item vectors, final cutoff
T = np.load(f"{D}/data/train.npz"); NU = int(np.load(f"{D}/data/meta.npz")["n_users"])
ru, ri, rc, rev = T["r_user"], T["r_item"], T["r_click"].astype(bool), T["r_ev"]
# skip-aware Rocchio taste from ALL train rows (clicks minus shrunk skip mean), as in user_geom.py
Qa = np.zeros((NU, 8)); np.add.at(Qa, ru[rc], V[ri[rc]]); n = np.bincount(ru[rc], minlength=NU); Qa /= np.maximum(n, 1)[:, None]
Qb = np.zeros((NU, 8)); np.add.at(Qb, ru[~rc], V[ri[~rc]]); ns = np.bincount(ru[~rc], minlength=NU); Qb /= np.maximum(ns, 1)[:, None]
print(f"users {NU:,}; click-count quantiles (users with >=1 click) {np.percentile(n[n>0],[50,80,90,99]).astype(int)}")
rng = np.random.default_rng(0)
def report(mask, tag):
    Q = Qa[mask] - 0.8 * (ns[mask] / (ns[mask] + 50))[:, None] * Qb[mask]
    Dn = Q / np.linalg.norm(Q, axis=1, keepdims=True)
    print(f"\n== {tag}: {mask.sum():,} users ==")
    print("  mean resultant length (0 = no common direction):", round(float(np.linalg.norm(Dn.mean(0))), 4), " null:", round(float(np.linalg.norm((lambda z: z/np.linalg.norm(z,axis=1,keepdims=True))(rng.standard_normal(Dn.shape)).mean(0))), 4))
    W = np.linalg.svd(Dn - Dn.mean(0), full_matrices=False)
    print("  variance share per PC:", np.round(W[1] ** 2 / (W[1] ** 2).sum(), 3))
    print("  excess kurtosis per PC (uniform on S^7 = -0.6):", np.round(kurtosis((Dn - Dn.mean(0)) @ W[2].T, axis=0), 2))
    null = rng.standard_normal(Dn.shape); null /= np.linalg.norm(null, axis=1, keepdims=True)
    for k in (4, 8, 16, 32, 64):
        a = MiniBatchKMeans(k, random_state=0, n_init=3, batch_size=4096).fit(Dn).inertia_
        b = MiniBatchKMeans(k, random_state=0, n_init=3, batch_size=4096).fit(null).inertia_
        print(f"  k-means k={k:>2}: inertia ratio users/uniform {a/b:.3f}   (<<1 = archetypes; noise in the estimate pushes the ratio UP, not down)")
    # nearest-neighbour test: fraction of users whose nearest neighbour is closer than the uniform null's median NN distance
    sub = Dn[rng.choice(len(Dn), min(6000, len(Dn)), replace=False)]
    nn = lambda A: np.sort(np.sqrt(np.maximum(2 - 2 * (A @ A.T), 0)) + np.eye(len(A)) * 9, axis=1)[:, 0]
    nl = rng.standard_normal(sub.shape); nl /= np.linalg.norm(nl, axis=1, keepdims=True)
    print(f"  median NN angle-distance users {np.median(nn(sub)):.3f} vs uniform null {np.median(nn(nl)):.3f} (lower = clumpier)")
report(n >= np.percentile(n[n > 0], 80), "top-20%% users by clicks (>= %d clicks)" % np.percentile(n[n > 0], 80))
report(n >= 40, "users with >= 40 clicks (best-estimated directions)")
