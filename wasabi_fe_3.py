"""Fresh-eyes diag 3 (Fable): price the levers on a toy of the reverse-engineered generator (no data needed).
MNL + outside option, 8-sphere tastes, beta 4.7, c_u ~ N(2.8, 0.6^2), random slates of 10.
Degrade the user taste (cos to truth) and the outside utility (noise sd) to land near the team's val AUC, then report
the global AUC from fixing each part alone, and the split of AUC between within-event and has-click.
"""
import numpy as np
from sklearn.metrics import roc_auc_score as AUC

rng = np.random.default_rng(0)
E, K, D, B = 120000, 10, 8, 4.7


def sph(n):
    x = rng.standard_normal((n, D)); return x / np.linalg.norm(x, axis=1, keepdims=True)


u = sph(E); v = sph(E * K).reshape(E, K, D); c = rng.normal(2.8, 0.6, E)
U = B * np.einsum("ed,ekd->ek", u, v)
eU = np.exp(U); den = np.exp(c) + eU.sum(1)
P = eU / den[:, None]
cum = np.cumsum(np.c_[P, 1 - P.sum(1)], 1); r = rng.random(E)[:, None]
ch = (r > cum).sum(1)
y = np.zeros((E, K), np.int8); m = ch < K; y[np.flatnonzero(m), ch[m]] = 1
print(f"no-click rate {1 - y.sum() / E:.3f}  oracle global AUC {AUC(y.ravel(), P.ravel()):.4f}")


def noisy_u(cos):
    # u_hat = cos*u + sin*w, w orthogonal unit
    w = sph(E); w -= (w * u).sum(1, keepdims=True) * u; w /= np.linalg.norm(w, axis=1, keepdims=True)
    return cos * u + np.sqrt(1 - cos ** 2) * w


def score(uh, ch_, beta=B):
    Uh = beta * np.einsum("ed,ekd->ek", uh, v)
    eh = np.exp(Uh); return eh / (np.exp(ch_) + eh.sum(1))[:, None]


def within(y, p):
    # mean within-event AUC over events with a click
    a = []
    for e in np.flatnonzero(y.sum(1) == 1)[:20000]:
        a.append(AUC(y[e], p[e]))
    return np.mean(a)


for cos in (0.7, 0.8, 0.9):
    for csd in (0.0, 0.4, 0.6):
        uh = noisy_u(cos)
        # shrunk c estimate: true c + noise, shrunk to the mean (posterior-mean-like)
        cn = c + rng.normal(0, csd, E)
        lam = 0.36 / (0.36 + csd ** 2)
        chh = 2.8 + lam * (cn - 2.8)
        # beta tempered for noisy taste (posterior-predictive-ish): pick best of a few
        best = max((AUC(y.ravel(), score(uh, chh, b).ravel()), b) for b in (2.5, 3.5, 4.7))
        pu = score(uh, c, best[1]); pc = score(u, chh)
        print(f"cos {cos:.1f} c_sd {csd:.1f}: global {best[0]:.4f} (beta {best[1]})  fix-c {AUC(y.ravel(), pu.ravel()):.4f}"
              f"  fix-u {AUC(y.ravel(), pc.ravel()):.4f}  within {within(y, score(uh, chh, best[1])):.4f}", flush=True)
