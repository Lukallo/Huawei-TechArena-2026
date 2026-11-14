"""Self-tests for toolkit/valid.py. Run: python toolkit/test_valid.py"""
import os
import sys
import tempfile
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from toolkit.valid import AUC, GroupRank, LogLoss, gate, halves, noise_cost, paired_bootstrap, preregister  # noqa


def _brute_auc(y, s, w=None):
    w = np.ones(len(y)) if w is None else w
    pos, neg = np.flatnonzero(y == 1), np.flatnonzero(y == 0)
    num = den = 0.0
    for i in pos:
        cmp = (s[i] > s[neg]) + 0.5 * (s[i] == s[neg])
        num += w[i] * (w[neg] * cmp).sum()
        den += w[i] * w[neg].sum()
    return num / den


def test_auc_matches_bruteforce_with_ties_and_weights():
    rng = np.random.default_rng(0)
    y = rng.integers(0, 2, 400)
    s = np.round(rng.normal(size=400) + y, 1)  # lots of ties
    w = rng.poisson(1.0, 400).astype(float)
    m = AUC(y, s)
    assert abs(m() - _brute_auc(y, s)) < 1e-12
    assert abs(m(w) - _brute_auc(y, s, w)) < 1e-12


def test_ndcg_hit_mrr_small_case():
    # group A: items scored [.9,.8,.1], positive is 2nd -> ndcg=1/log2(3), hit@1=0, mrr=.5
    # group B: positive first -> 1, 1, 1
    y = np.array([0, 1, 0, 1, 0])
    s = np.array([.9, .8, .1, .7, .2])
    g = np.array(["A", "A", "A", "B", "B"])
    assert abs(GroupRank(y, s, g, "ndcg@10")() - (1 / np.log2(3) + 1) / 2) < 1e-12
    assert GroupRank(y, s, g, "hit@1")() == 0.5
    assert GroupRank(y, s, g, "mrr")() == 0.75


def test_halves_stable_and_balanced():
    g = np.arange(10_000).astype(str)
    h = halves(g)
    assert (h == halves(g)).all() and 0.47 < h.mean() < 0.53


def _sim(effect, n_users=3000, per=20, seed=0):
    rng = np.random.default_rng(seed)
    g = np.repeat(np.arange(n_users), per)
    u = rng.normal(size=n_users)[g]
    x = rng.normal(size=len(g))
    y = (rng.random(len(g)) < 1 / (1 + np.exp(-(u + x - 1.5)))).astype(int)
    base = u + rng.normal(size=len(g))
    cand = base + effect * x
    return y, base, cand, g, x


def test_gate_pass_on_real_gain_fail_on_null():
    y, base, cand, g, _ = _sim(0.5)
    assert gate(y, base, cand, g, "auc", noise=0.0, n_boot=200)["verdict"] == "PASS"
    y, base, _, g, _ = _sim(0.0)
    null = base + 0.3 * np.random.default_rng(9).normal(size=len(base))
    assert gate(y, base, null, g, "auc", noise=0.0, n_boot=200)["verdict"] == "FAIL"


def test_gate_requires_preregistration():
    y, base, cand, g, _ = _sim(0.5)
    with tempfile.TemporaryDirectory() as d:
        L = os.path.join(d, "ledger.jsonl")
        try:
            gate(y, base, cand, g, noise=0.0, ledger=L, name="x", n_boot=50)
            raise AssertionError("should refuse")
        except RuntimeError:
            pass
        preregister(L, "x", {"w": 0.5}, "auc")
        assert gate(y, base, cand, g, noise=0.0, ledger=L, name="x", n_boot=50)["verdict"] == "PASS"
        assert sum(1 for _ in open(L)) == 2


def test_noise_cost_positive_and_quadratic():
    y, base, _, g, x = _sim(0.0, n_users=2000)
    base = base / base.std()
    nc = noise_cost(y, base, x, g, weights=(0.1, 0.2, 0.4), n_perm=3)  # global shuffle for AUC
    L = nc["loss_by_weight"]
    assert nc["k"] > 0 and L[0.4] > L[0.1]


def test_logloss_direction():
    y, base, cand, g, _ = _sim(0.5)
    sig = lambda z: 1 / (1 + np.exp(-(z - 1.5)))
    r = paired_bootstrap(y, sig(base), sig(cand), g, "logloss", n_boot=100)
    assert r["delta"] > 0 and r["p_better"] > 0.9  # sign-adjusted: lower logloss = positive delta


def test_speed_1m_rows():
    y, base, cand, g, _ = _sim(0.1, n_users=50_000, per=20)
    t = time.monotonic()
    paired_bootstrap(y, base, cand, g, "auc", n_boot=100)
    dt = time.monotonic() - t
    print(f"  (1M rows, 100 boots: {dt:.1f}s)")
    assert dt < 120


# ---- regressions from the independent review (2026-11-08) -------------------------------------------

def test_ties_pessimistic_and_order_independent():
    y = np.array([1, 0, 0, 0]); s = np.zeros(4); g = np.zeros(4)
    a = GroupRank(y, s, g, "mrr")(); b = GroupRank(y[::-1], s, g, "mrr")()
    assert a == b == 0.25


def test_noise_cost_never_negative_with_between_group_signal():
    rng = np.random.default_rng(3)
    G = 2000; g = np.repeat(np.arange(G), 10); ug = rng.normal(size=G)[g]
    y = (rng.random(len(g)) < 1 / (1 + np.exp(-(ug - 1)))).astype(int)
    base = rng.normal(size=len(g))                      # weak base, so a column carrying ug would "help"
    nc = noise_cost(y, base, ug + 0.1 * rng.normal(size=len(g)), g, n_perm=3)
    assert nc["k"] >= 0


def test_halves_int_float_same():
    assert (halves(np.arange(500)) == halves(np.arange(500).astype(float))).all()


def test_gate_guards():
    y, base, cand, g, _ = _sim(0.5)
    with tempfile.TemporaryDirectory() as d:
        L = os.path.join(d, "l.jsonl")
        preregister(L, "x", {}, "logloss")
        for bad in (dict(metric="auc"),):
            try:
                gate(y, base, cand, g, noise=0.0, ledger=L, name="x", n_boot=20, **bad); raise AssertionError
            except RuntimeError:
                pass
        preregister(L, "y", {}, "auc")
        gate(y, base, cand, g, noise=0.0, ledger=L, name="y", n_boot=20)
        try:
            gate(y, base, cand, g, noise=0.0, ledger=L, name="y", n_boot=20, seed=5); raise AssertionError
        except RuntimeError:
            pass
        gate(y, base, cand, g, noise=0.0, ledger=L, name="y", n_boot=20, seed=5, rerun=True)
    try:
        gate(y, base, cand, g, n_boot=20); raise AssertionError
    except ValueError:
        pass


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            t = time.monotonic()
            fn()
            print(f"PASS {name} ({time.monotonic() - t:.1f}s)")
