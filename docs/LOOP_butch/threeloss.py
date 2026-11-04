import sys; sys.path.insert(0, "/root/w/s")
import numpy as np
from math import erf, sqrt
from wauc import Sc, subsets, E
L = lambda f: np.load(f).astype(np.float64).ravel(); D = "/root/w/dl/"
p5 = L(D + "box2_PROBE_P5_va.npy")
C = {"P6": L(D + "box2_PROBE_P6_va.npy"), "P9": L("/root/w/cand/box2_PROBE_P9_va.npy"), "P10": L(D + "P10_va.npy")}
pub = {"P6": -0.000016, "P9": -0.000039, "P10": -0.000048}
S5 = Sc(p5); S = {k: Sc(v) for k, v in C.items()}; one = np.ones(E)
d0 = {k: S[k].auc(one) - S5.auc(one) for k in C}
# 30 % public-like subsets WITHOUT inner bootstrap: deviation of subset delta from full delta = split noise (scaled to eval)
D_ = {k: [] for k in C}; g = np.random.default_rng(9); k30 = int(E * 0.3)
for _ in range(1500):
    w = np.zeros(E); w[g.choice(E, k30, replace=False)] = 1
    a5 = S5.auc(w)
    for k in C: D_[k].append(S[k].auc(w) - a5 - d0[k])
M = np.array([D_[k] for k in C]) * sqrt(k30 / (52939 * 0.3)) * sqrt((1 - 0.3 * 52939 / 52939) / (1 - 0.3))  # scale to eval public size
sd = M.std(1); R = np.corrcoef(M)
print("val in-sample deltas:", {k: round(v, 6) for k, v in d0.items()})
print("public split-noise sd (vs full eval):", dict(zip(C, np.round(sd, 7)))); print("noise correlation:\n", np.round(R, 3))
Phi = lambda z: 0.5 * (1 + erf(z / sqrt(2)))
for k in C:
    print(f"{k}: public {pub[k]:+.6f}; z if true gain 0: {pub[k] / sd[list(C).index(k)]:+.2f} (P {Phi(pub[k] / sd[list(C).index(k)]):.4f}); z if true = val: {(pub[k] - d0[k]) / sd[list(C).index(k)]:+.2f}")
# joint: Mahalanobis of the observed public vector under true gains 0 (and = val)
x0 = np.array([pub[k] for k in C]); Sig = np.cov(M)
for lab, mu in (("true 0", np.zeros(3)), ("true = val", np.array([d0[k] for k in C]))):
    r = x0 - mu; m2 = r @ np.linalg.solve(Sig, r)
    sims = np.random.default_rng(1).multivariate_normal(mu, Sig, 200000); allbelow = np.mean(np.all(sims <= x0, 1))
    print(f"joint {lab}: Mahalanobis^2 {m2:.1f} (df 3); P(all three <= observed) {allbelow:.5f}")
# noise-injection: what does adding pure noise of the same scale cost?
rng = np.random.default_rng(0)
for k, col, gg in (("P10 J6", L(D + "box1_j6n16_va.npy"), 0.025), ("P6 s2pt", L(D + "box4_s2pt_va.npy"), 0.024), ("L1", L(D + "box4_L1_va.npy"), 0.4)):
    sh = col[rng.permutation(len(col))]                          # misaligned column (rows shuffled)
    print(f"{k}: adding the column ROW-SHUFFLED at g {gg}: delta {Sc(p5 + gg * sh).auc(one) - S5.auc(one):+.6f}; correct column {Sc(p5 + gg * col).auc(one) - S5.auc(one):+.6f}")
