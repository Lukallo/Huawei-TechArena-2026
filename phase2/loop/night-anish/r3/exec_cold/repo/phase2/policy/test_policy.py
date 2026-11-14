#!/usr/bin/env python3
"""Tests for phase2/policy (OPE estimators + capped assignment solver). CPU, numpy + scipy, ~1 min.

    python phase2/policy/test_policy.py
"""
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import ope  # noqa: E402
import solver  # noqa: E402

FAILS = []


def check(name, ok, detail=""):
    print(f"{'PASS' if ok else 'FAIL'}  {name}  {detail}")
    if not ok:
        FAILS.append(name)


# ------------------------------------------------------------------ OPE on a bandit with a known truth
def bandit(n, K, rng):
    """Contexts with a true win probability per arm; arm picks map arms to items (arms 3 and 4 often share an
    item, as 'recent' and 'best' do in the stateless learner)."""
    r = rng.beta(1.5, 6.0, (n, K))
    picks = np.tile(np.arange(K)[:, None], (1, n)) + 100 * np.arange(n)[None, :]
    same = rng.random(n) < 0.4
    picks[4, same] = picks[3, same]
    r[same, 4] = r[same, 3]
    return r, picks


def one_rep(rng, n=2000, K=5, eps=0.3, target=1, model_noise=0.0, model_bias=0.0):
    r, picks = bandit(n, K, rng)
    mu_arm = np.full(K, eps / K)
    mu_arm[0] += 1 - eps
    arm = np.minimum(np.searchsorted(np.cumsum(mu_arm), rng.random(n), side="right"), K - 1)
    items = picks[arm, np.arange(n)]
    y = (rng.random(n) < r[np.arange(n), arm]).astype(float)
    mu = ope.item_propensity(mu_arm, picks, items)
    onehot = np.eye(K)[target]
    pi = ope.item_propensity(onehot, picks, items)
    q = np.clip(r + model_bias + model_noise * rng.standard_normal(r.shape), 1e-3, 1 - 1e-3)
    q_log = q[np.arange(n), arm]
    q_pi = q[:, target]
    truth_exp = float(r[:, target].mean())                         # expected value of the target on these users
    return ope.estimate_all(y, mu, pi, q_log, q_pi), truth_exp


def test_ope():
    rng = np.random.default_rng(0)
    reps = 300
    for label, kw in [("good model", dict(model_noise=0.03)), ("biased model", dict(model_bias=0.08, model_noise=0.05))]:
        errs = {k: [] for k in ("IPS", "SNIPS", "DM", "DR", "SNDR")}
        cover = {k: 0 for k in errs}
        for _ in range(reps):
            est, t = one_rep(rng, **kw)
            for k, e in est.items():
                errs[k].append(e.value - t)
                cover[k] += e.lo <= t <= e.hi
        for k in ("IPS", "SNIPS", "DR", "SNDR"):
            e = np.array(errs[k])
            bias_z = abs(e.mean()) / (e.std(ddof=1) / np.sqrt(reps))
            check(f"OPE {label}: {k} unbiased", bias_z < 3.5, f"bias {e.mean():+.4f} (z {bias_z:.1f}), rmse {np.sqrt((e**2).mean()):.4f}")
            cov = cover[k] / reps
            check(f"OPE {label}: {k} 95% CI coverage", 0.90 <= cov <= 0.99, f"{cov:.3f}")
        if label == "biased model":
            dm_bias = np.mean(errs["DM"])
            check("OPE biased model: DM is biased (DR corrects it)", dm_bias > 0.05, f"DM bias {dm_bias:+.4f}")
        else:
            r_dr, r_ips = np.sqrt(np.mean(np.square(errs["DR"]))), np.sqrt(np.mean(np.square(errs["IPS"])))
            check("OPE good model: DR rmse < IPS rmse", r_dr < r_ips, f"DR {r_dr:.4f} vs IPS {r_ips:.4f}")


def test_ope_units():
    pic = np.array([[1, 2, 3], [1, 5, 3], [9, 2, 3]])            # 3 arms x 3 users
    mu = ope.item_propensity([0.5, 0.3, 0.2], pic, np.array([1, 2, 3]))
    check("item_propensity adds arms that pick the same item", np.allclose(mu, [0.8, 0.7, 1.0]), str(mu))
    y = np.array([1, 0, 1, 0.0])
    e = ope.estimate_all(y, np.full(4, 0.5), np.ones(4))
    check("IPS with pi=1, mu=0.5 doubles the mean", abs(e["IPS"].value - 1.0) < 1e-12, str(e["IPS"]))
    check("SNIPS with constant weights = plain mean", abs(e["SNIPS"].value - 0.5) < 1e-12, str(e["SNIPS"]))
    try:
        ope.weights(np.ones(2), np.array([0.5, 0.0]))
        check("mu = 0 is refused", False)
    except ValueError:
        check("mu = 0 is refused", True)
    rng = np.random.default_rng(1)
    q = rng.random(5000) * 0.5
    y = (rng.random(5000) < np.clip(q * 1.6, 0, 1)).astype(float)
    qc, ab = ope.calibrate_reward(q, y)
    ll = lambda p: -np.mean(y * np.log(np.clip(p, 1e-9, 1)) + (1 - y) * np.log(np.clip(1 - p, 1e-9, 1)))  # noqa
    check("calibrate_reward (cross-fitted) lowers log loss", ll(qc) < ll(q), f"{ll(q):.4f} -> {ll(qc):.4f}, ab {ab}")
    e = ope.estimate_all(y, np.full(len(y), 0.5), np.ones(len(y)), n_boot=200)
    check("bootstrap interval contains the estimate", e["SNIPS"].lo <= e["SNIPS"].value <= e["SNIPS"].hi, str(e["SNIPS"]))


# ------------------------------------------------------------------ solver
def instance(n, k, n_items, rng, zipf=1.1):
    pop = 1.0 / np.arange(1, n_items + 1) ** zipf
    pop /= pop.sum()
    cand = np.stack([rng.choice(n_items, k, replace=False, p=pop) for _ in range(n)])
    vals = rng.random((n, k)) * 0.3 + 0.7 * pop[cand] / pop.max()
    return vals, cand


def lp_opt(vals, cand, cap):
    from scipy.optimize import linprog
    from scipy.sparse import coo_matrix
    n, k = vals.shape
    items = np.unique(cand)
    col = np.arange(n * k)
    A_user = coo_matrix((np.ones(n * k), (np.repeat(np.arange(n), k), col)), shape=(n, n * k))
    imap = {i: r for r, i in enumerate(items)}
    A_item = coo_matrix((np.ones(n * k), ([imap[i] for i in cand.ravel()], col)), shape=(len(items), n * k))
    from scipy.sparse import vstack
    res = linprog(-vals.ravel(), A_ub=vstack([A_user, A_item]), b_ub=np.r_[np.ones(n), np.full(len(items), cap)],
                  bounds=(0, 1), method="highs")
    return -res.fun


def test_solver():
    rng = np.random.default_rng(0)
    # cap = inf -> argmax
    vals, cand = instance(300, 10, 200, rng)
    it, info = solver.solve(vals, cand, np.inf)
    check("solver cap=inf equals argmax", np.array_equal(it, cand[np.arange(300), vals.argmax(1)]))
    gaps, placed = [], []
    for s in range(6):
        rng = np.random.default_rng(s)
        n, k, m = 400, 10, 150
        vals, cand = instance(n, k, m, rng)
        for cap in (5, 12):
            it, info = solver.solve(vals, cand, cap, strict=True)        # strict = the LP's problem (users may get none)
            cnt = np.bincount(it[it >= 0], minlength=m)
            if cnt.max() > cap:
                check(f"solver feasible seed {s} cap {cap}", False, f"max count {cnt.max()}")
            opt = lp_opt(vals, cand, cap)
            gaps.append((opt - info["objective"]) / opt)
            placed.append(((it >= 0).sum(), round(lp_opt(np.ones_like(vals), cand, cap))))
    check("solver (strict): caps hold in every small case", not any("feasible" in f for f in FAILS))
    check("solver within 0.1% of the LP optimum (mean and worst)", np.mean(gaps) < 0.001 and max(gaps) < 0.001,
          f"gaps mean {np.mean(gaps):.4%}, worst {max(gaps):.4%}")
    short = sum(mx - got for got, mx in placed)
    check("solver places (almost) as many users as possible", short <= 0.01 * sum(mx for _, mx in placed),
          f"placed {sum(g for g, _ in placed)} of max {sum(mx for _, mx in placed)} over 12 cases")
    greedy_gaps = []
    for s in range(3):
        rng = np.random.default_rng(s)
        vals, cand = instance(400, 10, 150, rng)
        cap = 5
        g = _greedy(vals, cand, cap)
        greedy_gaps.append((lp_opt(vals, cand, cap) - g) / lp_opt(vals, cand, cap))
    print(f"      (reference: plain greedy by value is {np.mean(greedy_gaps):.2%} below the LP optimum)")
    # infeasible user: all candidates capped
    vals = np.array([[0.9, 0.8], [0.9, 0.8], [0.9, 0.8]])
    cand = np.array([[0, 1], [0, 1], [0, 1]])
    it, info = solver.solve(vals, cand, 1, strict=True)
    check("strict: a user with every candidate full gets -1", sorted(it.tolist()) == [-1, 0, 1] and info["overflow"] == 1,
          str(it))
    it, info = solver.solve(vals, cand, 1)
    check("non-strict: overflow user keeps the unconstrained best, counted", info["overflow"] == 1 and (it >= 0).all())
    # padding and dict caps
    vals = np.array([[0.5, -np.inf, 0.1], [0.4, 0.3, np.nan]])
    cand = np.array([[3, -1, 4], [3, 5, -1]])
    it, _ = solver.solve(vals, cand, {3: 1})
    check("padding ignored, dict cap honoured", sorted(it.tolist()) == [3, 5], str(it))
    # interface policy wrapper
    sc = np.array([[0.9, 0.8], [0.9, 0.1]])
    cd = np.array([[7, 8], [7, 9]])
    out = solver.policy(sc, cd, np.array([[1.0, 0.0], [0.0, 0.0]]), lam=0.5)
    check("policy(): rival penalty without cap", out.tolist() == [8, 7], str(out))
    out = solver.policy(sc, cd, None, cap=1)
    check("policy(): cap 1 moves the user who loses least", out.tolist() == [8, 7], str(out))


def _greedy(vals, cand, cap):
    o = np.argsort(-vals.ravel())
    n, k = vals.shape
    done = np.zeros(n, bool)
    left = {}
    tot = 0.0
    for f in o:
        u, j = divmod(f, k)
        i = cand[u, j]
        if done[u] or left.get(i, cap) <= 0:
            continue
        done[u] = True
        left[i] = left.get(i, cap) - 1
        tot += vals[u, j]
    return tot


def test_solver_speed():
    rng = np.random.default_rng(7)
    n, k, m = 100_000, 50, 20_000
    pop = 1.0 / np.arange(1, m + 1) ** 1.05
    pop /= pop.sum()
    cand = rng.choice(m, (n, k), p=pop)                       # duplicates within a row are allowed
    vals = rng.random((n, k)) * 0.3 + 0.7 * pop[cand] / pop.max()
    t = time.monotonic()
    it, info = solver.solve(vals, cand, solver.cap_from_share(n, 0.01))
    el = time.monotonic() - t
    cnt = np.bincount(it[it >= 0], minlength=m)
    check("solver 100k users x 50 candidates < 10 s, caps hold", el < 10 and cnt.max() <= 1000 and info["overflow"] == 0,
          f"{el:.1f}s, auction rounds {info['rounds']}, unplaced after auction {info['unplaced_after_auction']}, "
          f"objective {info['objective']:.0f} vs uncapped {info['free_objective']:.0f}")


if __name__ == "__main__":
    t0 = time.time()
    test_ope_units()
    test_ope()
    test_solver()
    test_solver_speed()
    print(f"\n{'ALL PASS' if not FAILS else 'FAILED: ' + ', '.join(FAILS)} ({time.time() - t0:.0f}s)")
    sys.exit(1 if FAILS else 0)
