"""Exact E[exp(beta u.v)] for independent u ~ vMF(mu_u, k_u), v ~ vMF(mu_v, k_v) on the 8-sphere (Gegenbauer series)."""
import numpy as np
from scipy.special import ive, gammaln
D = 8; NU_ = D / 2 - 1            # nu = 3
def log_joint(beta, ku, kv, t, n_terms=40):
    """log E[exp(beta u.v)]; ku, kv, t (= mu_u . mu_v) are arrays of equal shape."""
    ku = np.maximum(ku, 1e-8); kv = np.maximum(kv, 1e-8)
    C_prev, C = np.ones_like(t), 2 * NU_ * t
    rku0, rkv0 = ive(NU_, ku), ive(NU_, kv)
    total = np.zeros_like(t, dtype=np.float64)
    for n in range(n_terms):
        Cn = C_prev if n == 0 else C
        rn = (ive(NU_ + n, ku) / rku0) * (ive(NU_ + n, kv) / rkv0)
        total += (NU_ + n) * ive(NU_ + n, beta) * rn * Cn
        if n >= 1:
            C_next = (2 * t * (n + NU_) * C - (n + 2 * NU_ - 1) * C_prev) / (n + 1)
            C_prev, C = C, C_next
    # E = Gamma(nu) (beta/2)^(-nu) * exp(beta) * sum (since ive = I*exp(-beta))
    return gammaln(NU_) - NU_ * np.log(beta / 2) + beta + np.log(np.maximum(total, 1e-300))
def sample_vmf(mu, k, n, rng):
    """Wood (1994) sampler for vMF on S^(D-1)."""
    d = D; b = (-2 * k + np.sqrt(4 * k * k + (d - 1) ** 2)) / (d - 1); x0 = (1 - b) / (1 + b)
    c = k * x0 + (d - 1) * np.log(1 - x0 * x0); w = np.empty(n); i = 0
    while i < n:
        z = rng.beta((d - 1) / 2, (d - 1) / 2, n); u = rng.random(n)
        ww = (1 - (1 + b) * z) / (1 - (1 - b) * z); ok = k * ww + (d - 1) * np.log(1 - x0 * ww) - c >= np.log(u)
        take = ww[ok][: n - i]; w[i:i + len(take)] = take; i += len(take)
    v = rng.standard_normal((n, d)); v -= (v @ mu)[:, None] * mu; v /= np.linalg.norm(v, axis=1, keepdims=True)
    return w[:, None] * mu + np.sqrt(1 - w * w)[:, None] * v
if __name__ == "__main__":
    rng = np.random.default_rng(0)
    for beta, ku, kv, t in ((4.0, 3.0, 10.0, 0.5), (4.6, 20.0, 5.0, 0.2), (6.7, 50.0, 2.0, -0.3), (4.6, 5.0, 50.0, 0.8)):
        mu_u = np.zeros(D); mu_u[0] = 1; mu_v = np.zeros(D); mu_v[0] = t; mu_v[1] = np.sqrt(1 - t * t)
        U = sample_vmf(mu_u, ku, 400000, rng); V = sample_vmf(mu_v, kv, 400000, rng)
        mc = np.exp(beta * np.einsum("ij,ij->i", U, V)).mean()
        ser = np.exp(log_joint(beta, np.array([ku]), np.array([kv]), np.array([t]))[0])
        print(f"beta {beta} k_u {ku} k_v {kv} t {t:+.1f}:  series {ser:.4f}   Monte Carlo {mc:.4f}")
