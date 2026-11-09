import numpy as np
from scipy.stats import kurtosis
from sklearn.cluster import MiniBatchKMeans
import sph_user_exp as U
P, F32 = U.P, U.F32
Q = U.Qa - 0.8 * (U.S.ns / (U.S.ns + 50)) * U.Qb
n = np.bincount(U.X.lu, minlength=P.NU)
act = n >= np.percentile(n[n > 0], 80)
D = Q[act] / np.linalg.norm(Q[act], axis=1, keepdims=True)
print(f"active users (top 20% by clicks, >= {np.percentile(n[n > 0], 80):.0f} clicks): {act.sum():,}")
print("mean direction length (0 = no common direction):", round(float(np.linalg.norm(D.mean(0))), 4))
W = np.linalg.svd(D - D.mean(0), full_matrices=False)
print("variance share per principal direction:", np.round(W[1] ** 2 / (W[1] ** 2).sum(), 3))
print("excess kurtosis per direction (uniform on 8-sphere = -0.6):", np.round(kurtosis((D - D.mean(0)) @ W[2].T, axis=0), 2))
rng = np.random.default_rng(0); null = rng.standard_normal(D.shape); null /= np.linalg.norm(null, axis=1, keepdims=True)
for k in (4, 8, 16, 32):
    r = MiniBatchKMeans(k, random_state=0, n_init=3).fit(D).inertia_ / MiniBatchKMeans(k, random_state=0, n_init=3).fit(null).inertia_
    print(f"  k-means k={k:>2}: inertia ratio users/uniform {r:.3f}  (well below 1 = archetypes)")
