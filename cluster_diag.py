import numpy as np
from sklearn.cluster import MiniBatchKMeans
z = np.load("data/ft_c1737936000_k12_r0.4_c0.35_e8.npz")  # final-cutoff fine-tuned item vectors
V = z["V"]; T = np.load("data/train.npz"); E = np.load("data/eval.npz")
L = np.concatenate([T["h_item"], E["h_item"]]); ic = np.bincount(L, minlength=len(V))
good = ic >= 40   # well-estimated items only, so noise doesn't hide structure
Vg = V[good] / np.linalg.norm(V[good], axis=1, keepdims=True)
print(f"items with >=40 clicks: {good.sum():,}")
norms = np.linalg.norm(V[good], axis=1); print("vector norm quantiles:", np.round(np.percentile(norms, [5, 25, 50, 75, 95]), 2))
rng = np.random.default_rng(0)
null = rng.standard_normal(Vg.shape) @ np.linalg.cholesky(np.cov(Vg.T) + 1e-9 * np.eye(12)).T
null /= np.linalg.norm(null, axis=1, keepdims=True)
print("k-means: inertia ratio real/Gaussian-null (much < 1 => real clusters)")
for k in (5, 10, 20, 50, 100):
    ir = MiniBatchKMeans(k, random_state=0, n_init=3).fit(Vg).inertia_
    inl = MiniBatchKMeans(k, random_state=0, n_init=3).fit(null).inertia_
    print(f"  k={k:>3}: {ir / inl:.3f}")
# nearest-neighbour cosine distribution: genres would give a bimodal / very high NN similarity
S = Vg[:3000] @ Vg.T; np.fill_diagonal(S[:, :3000], -1)
nn = np.sort(S, 1)[:, -1]
Sn = null[:3000] @ null.T; np.fill_diagonal(Sn[:, :3000], -1)
print("nearest-neighbour cosine, real:", np.round(np.percentile(nn, [10, 50, 90]), 3), " null:", np.round(np.percentile(np.sort(Sn, 1)[:, -1], [10, 50, 90]), 3))
# 1-D projections: discrete latent values per dimension would show multi-modality (kurtosis << 3)
from scipy.stats import kurtosis
W = np.linalg.svd(V[good] - V[good].mean(0), full_matrices=False)[2]
P = (V[good] - V[good].mean(0)) @ W.T
print("excess kurtosis of principal components (0 = Gaussian, negative = multimodal/flat):", np.round(kurtosis(P, axis=0), 2))
