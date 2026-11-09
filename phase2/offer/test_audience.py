#!/usr/bin/env python3
"""Audience-view tests (no data, ~1 s): vector direction, shrinkage, prior, metadata prior, NewItemScorer modes,
GBDT "aud" group on a tiny make_synth-like fit is covered by gate_audience.py --dev (not here: needs a fit)."""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import audience as au  # noqa: E402
import offer  # noqa: E402


def test_vectors():
    rng = np.random.default_rng(0)
    d, nu = 8, 400
    T = au.unit(rng.standard_normal((nu, d))).astype(np.float32)
    target = au.unit(rng.standard_normal(d))
    # item 0: users close to `target` play it, the others skip; item 1: 2 exposures; item 2: none
    users = np.arange(nu)
    pos = T @ target > 0.2
    A, n, npos = au.audience_vectors(np.r_[users, [0, 1]], np.r_[np.zeros(nu, int), [1, 1]],
                                     np.r_[pos, [True, False]], T, 3, lam=5.0)
    assert n.tolist() == [nu, 2, 0] and npos[0] == pos.sum()
    cos = A[0] @ target / np.linalg.norm(A[0])
    assert cos > 0.9, cos                                       # points at the players' taste
    assert np.linalg.norm(A[1]) < 0.5 * np.linalg.norm(A[0])    # 2 exposures: shrunk toward 0
    assert np.allclose(A[2], 0)                                 # no exposures, no prior: 0
    prior = np.zeros((3, d), np.float32); prior[2] = target
    A2, _, _ = au.audience_vectors(users, np.zeros(nu, int), pos, T, 3, lam=5.0, prior=prior)
    assert np.allclose(A2[2], target, atol=1e-6)                # no exposures: the prior
    assert np.allclose(A2[0], A[0], atol=0.02)                  # many exposures: the prior barely matters
    # user ids outside the taste table count as exposures with a zero vector (no crash)
    A3, n3, _ = au.audience_vectors([nu + 5], [0], [True], T, 1)
    assert n3[0] == 1 and np.allclose(A3, 0)
    print("audience vectors: ok (cos to players' taste %.3f; shrink, prior, unknown users)" % cos)


def test_meta_prior():
    rng = np.random.default_rng(1)
    V = au.unit(rng.standard_normal((200, 6)))
    Mx = np.c_[V @ rng.standard_normal((6, 10)), rng.standard_normal((200, 2))]       # metadata = linear in V
    Mnew = np.r_[Mx, Mx[:5] * 1.0]

    def meta(ids):
        return Mnew[np.asarray(ids)]
    P = au.meta_prior(meta, V, np.arange(200, 205), 200, scale=0.3)
    assert P.shape == (5, 6) and np.allclose(np.linalg.norm(P, axis=1), 0.3, atol=1e-5)
    assert (np.einsum("nd,nd->n", au.unit(P), V[:5]) > 0.95).all()
    print("metadata prior: ok")


def test_scorer_modes():
    """NewItemScorer: mode 'aud' uses the audience columns; mode 'base' reproduces the old logit exactly."""
    rng = np.random.default_rng(2)
    s = offer.NewItemScorer()
    F = rng.standard_normal((500, len(offer.NEW_FEATURES))).astype(np.float32)
    y = (F[:, 6] + 0.3 * rng.standard_normal(500) > 0).astype(float)
    s.fit_weights(F, y)
    z_base = s.logit(F)
    old = ((F[:, :5] - s.mu) / s.sd) @ s.w[:-1] + s.w[-1]
    assert np.allclose(z_base, old)
    assert s.cols_a == [0, 1, 2, 3, 4, 6, 7]
    s.mode = "aud"
    z_aud = s.logit(F)
    acc = lambda z: ((z > 0) == y).mean()  # noqa: E731
    assert acc(z_aud) > acc(z_base) + 0.2, (acc(z_aud), acc(z_base))
    # a scorer unpickled from before the audience view (no wa) falls back to the base logit in mode 'aud'
    s.wa = None
    assert np.allclose(s.logit(F), z_base)
    print("NewItemScorer modes: ok (aud acc %.2f vs base %.2f on a toy signal)" % (acc(z_aud), acc(z_base)))


def test_build():
    """build(): audience columns are filled from the log; states without them give zeros."""
    rng = np.random.default_rng(3)
    V = au.unit(rng.standard_normal((50, 4))).astype(np.float32)
    taste = au.unit(rng.standard_normal((30, 4))).astype(np.float32)
    u = rng.integers(0, 30, 300); i = rng.integers(50, 55, 300); t = np.sort(rng.integers(0, 1000, 300))
    r = (np.einsum("nd,nd->n", taste[u], V[i - 50]) > 0).astype(int)
    st = offer.NewItemScorer.build((u, i, t, r), 1000, 10_000, V, lambda x: np.zeros(0, np.int64), taste, 50)
    assert st["ax"].shape == (55, 4) and st["nexp"][50:].sum() == 300 and np.allclose(st["ax"][:50], 0)
    s = offer.NewItemScorer()
    q = taste[:3]
    f = s.features(st, q, np.full((3, 2), -1), np.array([[50, 51], [52, 53], [54, 50]]))
    assert np.abs(f[:, 6]).sum() > 0 and (f[:, 7] > 0).all()
    st.pop("ax"); st.pop("nexp")
    f0 = s.features(st, q, np.full((3, 2), -1), np.array([[50, 51], [52, 53], [54, 50]]))
    assert (f0[:, 6:] == 0).all()
    print("NewItemScorer.build audience state: ok")


if __name__ == "__main__":
    test_vectors()
    test_meta_prior()
    test_scorer_modes()
    test_build()
    print("test_audience: all passed")
