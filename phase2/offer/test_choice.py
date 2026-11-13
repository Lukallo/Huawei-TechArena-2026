#!/usr/bin/env python3
"""Tests for the conditional-logit GBDT target (toolkit/gbdt.py task "choice", OfferModel(target="choice")).

  python phase2/offer/test_choice.py
"""
from __future__ import annotations

import os
import sys

import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path[:0] = [ROOT, os.path.join(ROOT, "phase2", "offer"), os.path.join(ROOT, "phase2", "market"),
                os.path.join(ROOT, "phase2", "market", "agents")]
from toolkit import gbdt  # noqa: E402

OK = []


def check(name, cond):
    print(("PASS " if cond else "FAIL ") + name)
    OK.append(bool(cond))


def test_softmax_grad():
    sizes = np.array([3, 2, 4])
    z = np.random.default_rng(0).standard_normal(sizes.sum())
    p = gbdt._group_softmax(z, sizes)
    sums = np.add.reduceat(p, np.r_[0, np.cumsum(sizes)[:-1]])
    check("group softmax sums to 1 per group", np.allclose(sums, 1.0))

    class D:
        def get_label(self):
            y = np.zeros(sizes.sum())
            y[[1, 3, 8]] = 1
            return y
    g, h = gbdt.choice_objective(sizes)(z, D())
    eps, y = 1e-6, D().get_label()

    def nll(zz):
        pp = gbdt._group_softmax(zz, sizes)
        return -np.log(pp[y > 0]).sum()
    num = np.array([(nll(z + eps * np.eye(len(z))[i]) - nll(z - eps * np.eye(len(z))[i])) / (2 * eps)
                    for i in range(len(z))])
    check("choice gradient = numerical gradient", np.allclose(g, num, atol=1e-5))
    check("choice hessian positive", (h > 0).all())


def test_recovers_mnl():
    """Slates of 6 items, utility = 2 x0 - x1; one choice per slate drawn from the softmax: the fitted margin must rank
    held-out items by the true utility."""
    rng = np.random.default_rng(1)
    n, k = 4000, 6
    X = rng.standard_normal((n * k, 3)).astype(np.float32)
    u = 2 * X[:, 0] - X[:, 1]
    sizes = np.full(n, k)
    p = gbdt._group_softmax(u, sizes).reshape(n, k)
    ch = np.array([rng.choice(k, p=r) for r in p])
    y = np.zeros(n * k, np.float32)
    y[np.arange(n) * k + ch] = 1
    g = np.repeat(np.arange(n), k)
    tr, va = g < 3000, g >= 3000
    m = gbdt.fit(X[tr], y[tr], X[va], y[va], task="choice", lib="lgb", device="cpu", gtr=g[tr], gva=g[va],
                 params=dict(learning_rate=0.1, num_leaves=15, min_data_in_leaf=50), rounds=300, early_stop=30)
    z = gbdt.predict(m, X[va])
    check("choice model: rank correlation with true utility > 0.8", np.corrcoef(np.argsort(np.argsort(z)),
                                                                          np.argsort(np.argsort(u[va])))[0, 1] > 0.8)
    try:
        gbdt.fit(X[tr], y[tr], task="choice", lib="xgb", device="cpu", gtr=g[tr])
        check("choice with lib=xgb is refused", False)
    except ValueError:
        check("choice with lib=xgb is refused", True)


def test_offermodel_target():
    import sim
    import lanea_lib as la
    w, hist = sim.World.generate(600, 300, 0)
    m = la.fit(hist, w.n_items, target="choice")
    check("OfferModel(target=choice) trains the choice task", m.task == "choice" and m.fit_info["target"] == "choice")
    req = sim.make_requests(w, 1, 200, 0, sim.t_end_of(w))
    cand, p = la.ranked(m, req, 20)
    fin = np.isfinite(p)
    check("choice scores in (0, 1) and sorted", ((p[fin] > 0) & (p[fin] < 1)).all()
          and (np.diff(np.where(fin, p, -1), axis=1) <= 1e-12).all())
    m2 = la.fit(hist, w.n_items)
    check("default target unchanged (binary)", m2.task == "binary" and m2.cfg["target"] == "click")


if __name__ == "__main__":
    test_softmax_grad()
    test_recovers_mnl()
    test_offermodel_target()
    print(f"{sum(OK)}/{len(OK)} passed")
    sys.exit(0 if all(OK) else 1)
