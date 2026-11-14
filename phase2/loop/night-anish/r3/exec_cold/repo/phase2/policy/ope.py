"""Off-policy evaluation (red-team item 9): estimate how a TARGET policy would have scored, from the responses that
a LOGGING policy (ours, with logged or recomputable propensities) actually got.

All estimators work per logged row u (one offer per request):
    y[u]       observed response of our logged offer (1 = chosen, 0 = not)
    mu[u]      logging probability of the logged item, mu(a_u | x_u) > 0
    pi[u]      target probability of the logged item, pi(a_u | x_u) (0/1 for a deterministic target)
    q_log[u]   reward model q(x_u, a_u)            (DM / DR only)
    q_pi[u]    reward model under the target, sum_a pi(a | x_u) q(x_u, a)   (DM / DR only)

    IPS    mean(w y)                                   w = pi / mu
    SNIPS  sum(w y) / sum(w)
    DM     mean(q_pi)
    DR     mean(q_pi + w (y - q_log))
    SNDR   mean(q_pi) + sum(w (y - q_log)) / sum(w)

Standard errors: per-row influence terms (sample sd / sqrt n); SNIPS / SNDR by the delta method. Optional
bootstrap percentile intervals. Propensities should be ITEM-level: when two arms of the logging policy pick the
same item for a user, their probabilities add (item_propensity does this); arm-level weights are unbiased too
but noisier. Pure numpy; no sim or model imports.

    est = estimate_all(y, mu, pi, q_log, q_pi)          # {name: Est(value, se, lo, hi)}
    print(table(est))
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

Z95 = 1.959963984540054


@dataclass
class Est:
    value: float
    se: float
    lo: float
    hi: float
    n: int
    ess: float          # effective sample size of the weights (n for DM)

    def __str__(self):
        return f"{self.value:.4f} ± {self.se:.4f} [{self.lo:.4f}, {self.hi:.4f}] (ess {self.ess:.0f})"


def _arr(*xs):
    out = [np.asarray(x, np.float64) for x in xs]
    n = len(out[0])
    for x in out:
        if x.shape != (n,):
            raise ValueError(f"all inputs must be 1-D of length {n}, got {x.shape}")
    return out


def ess(w):
    """Kish effective sample size of importance weights: (sum w)^2 / sum w^2."""
    w = np.asarray(w, np.float64)
    s2 = float((w * w).sum())
    return float(w.sum() ** 2 / s2) if s2 > 0 else 0.0


def weights(pi, mu, clip=None):
    """w = pi / mu, optionally clipped at `clip` (clipping trades bias for variance; report it if used)."""
    pi, mu = _arr(pi, mu)
    if (mu <= 0).any():
        raise ValueError("logging propensity mu must be > 0 for every logged row")
    w = pi / mu
    return np.minimum(w, clip) if clip is not None else w


def _mean_est(terms, w_for_ess):
    n = len(terms)
    v = float(terms.mean()) if n else float("nan")
    se = float(terms.std(ddof=1) / np.sqrt(n)) if n > 1 else float("inf")
    return Est(v, se, v - Z95 * se, v + Z95 * se, n, ess(w_for_ess))


def ips(y, w):
    y, w = _arr(y, w)
    return _mean_est(w * y, w)


def snips(y, w):
    y, w = _arr(y, w)
    sw = w.sum()
    if sw <= 0:
        return Est(float("nan"), float("inf"), float("nan"), float("nan"), len(y), 0.0)
    v = float((w * y).sum() / sw)
    se = float(np.sqrt(((w * (y - v)) ** 2).sum()) / sw)          # delta method
    return Est(v, se, v - Z95 * se, v + Z95 * se, len(y), ess(w))


def dm(q_pi):
    (q_pi,) = _arr(q_pi)
    return _mean_est(q_pi, np.ones_like(q_pi))


def dr(y, w, q_log, q_pi):
    y, w, q_log, q_pi = _arr(y, w, q_log, q_pi)
    return _mean_est(q_pi + w * (y - q_log), w)


def sndr(y, w, q_log, q_pi):
    y, w, q_log, q_pi = _arr(y, w, q_log, q_pi)
    sw = w.sum()
    n = len(y)
    if sw <= 0:
        return dm(q_pi)
    r = w * (y - q_log)
    c = float(r.sum() / sw)
    v = float(q_pi.mean()) + c
    # influence of each row: q_pi - mean(q_pi) + n * w (y - q_log - c) / sum w
    infl = (q_pi - q_pi.mean()) + n * w * ((y - q_log) - c) / sw
    se = float(infl.std(ddof=1) / np.sqrt(n)) if n > 1 else float("inf")
    return Est(v, se, v - Z95 * se, v + Z95 * se, n, ess(w))


def bootstrap(fn, arrays, n_boot=500, seed=0, alpha=0.05):
    """Percentile interval of fn(*resampled arrays) over rows (users). Returns (lo, hi, sd)."""
    rng = np.random.default_rng(seed)
    n = len(arrays[0])
    vals = np.empty(n_boot)
    for b in range(n_boot):
        ix = rng.integers(0, n, n)
        vals[b] = fn(*[a[ix] for a in arrays]).value
    vals = vals[np.isfinite(vals)]
    if not len(vals):
        return float("nan"), float("nan"), float("nan")
    return float(np.quantile(vals, alpha / 2)), float(np.quantile(vals, 1 - alpha / 2)), float(vals.std(ddof=1))


def estimate_all(y, mu, pi, q_log=None, q_pi=None, clip=None, n_boot=0, seed=0):
    """Every estimator that the inputs allow. With n_boot > 0 the intervals are bootstrap percentiles (the se stays
    analytic). Returns {name: Est}."""
    y, mu, pi = _arr(y, mu, pi)
    w = weights(pi, mu, clip)
    out = {"IPS": ips(y, w), "SNIPS": snips(y, w)}
    fns = {"IPS": (ips, (y, w)), "SNIPS": (snips, (y, w))}
    if q_log is not None and q_pi is not None:
        q_log, q_pi = _arr(q_log, q_pi)
        out.update(DM=dm(q_pi), DR=dr(y, w, q_log, q_pi), SNDR=sndr(y, w, q_log, q_pi))
        fns.update(DM=(dm, (q_pi,)), DR=(dr, (y, w, q_log, q_pi)), SNDR=(sndr, (y, w, q_log, q_pi)))
    if n_boot:
        for k, (fn, arrs) in fns.items():
            lo, hi, _ = bootstrap(fn, arrs, n_boot, seed)
            e = out[k]
            out[k] = Est(e.value, e.se, lo, hi, e.n, e.ess)
    return out


def item_propensity(arm_probs, picks, items):
    """Item-level probability that a policy offers items[u] to row u, when it draws arm k with probability
    arm_probs[k] (shape (K,) or (n, K)) and arm k offers picks[k, u]. Arms that pick the same item add up.

        mu = item_propensity(probs_logging, picks, logged_items)      # (n,)
        pi = item_propensity(onehot_target,  picks, logged_items)     # (n,), 0/1 for a deterministic target
    """
    picks = np.asarray(picks)
    K, n = picks.shape
    P = np.broadcast_to(np.asarray(arm_probs, np.float64), (n, K))
    return (P * (picks.T == np.asarray(items)[:, None])).sum(1)


def calibrate_reward(q, y, folds=2, seed=0, ridge=1e-3):
    """Cross-fitted Platt map of a reward model q (probabilities) to observed y: each fold's rows are mapped with
    coefficients fitted on the other folds, so DR stays honest. Returns (q_cal for the given rows, (a, b) fitted on
    all rows) where q_cal = sigmoid(a * logit(q) + b). Use the full-data (a, b) to map q_pi."""
    q, y = _arr(q, y)
    z = np.log(np.clip(q, 1e-6, 1 - 1e-6) / (1 - np.clip(q, 1e-6, 1 - 1e-6)))
    rng = np.random.default_rng(seed)
    fold = rng.integers(0, folds, len(y))
    out = np.empty_like(q)
    for f in range(folds):
        tr = fold != f
        a, b = _platt(z[tr], y[tr], ridge)
        out[~tr] = _sig(a * z[~tr] + b)
    return out, _platt(z, y, ridge)


def apply_platt(q, ab):
    q = np.clip(np.asarray(q, np.float64), 1e-6, 1 - 1e-6)
    return _sig(ab[0] * np.log(q / (1 - q)) + ab[1])


def _sig(x):
    return 1.0 / (1.0 + np.exp(-x))


def _platt(z, y, ridge):
    """Logistic regression y ~ sigmoid(a z + b) by Newton steps with a small ridge (identity map if degenerate)."""
    if len(y) < 10 or y.min() == y.max():
        return 1.0, 0.0
    a, b = 1.0, 0.0
    for _ in range(50):
        p = _sig(a * z + b)
        g = np.array([((p - y) * z).sum() + ridge * (a - 1), (p - y).sum()])
        s = p * (1 - p)
        H = np.array([[(s * z * z).sum() + ridge, (s * z).sum()], [(s * z).sum(), s.sum() + 1e-9]])
        try:
            d = np.linalg.solve(H, g)
        except np.linalg.LinAlgError:
            break
        a, b = a - d[0], b - d[1]
        if np.abs(d).max() < 1e-8:
            break
    return float(a), float(b)


def table(est, truth=None):
    """Plain-text table of estimates (and the error vs a known truth, in tests / shadow markets)."""
    lines = [f"{'estimator':<7} {'value':>8} {'se':>8} {'95% CI':>19} {'ess':>7}" + ("   error  in CI" if truth is not None else "")]
    for k, e in est.items():
        s = f"{k:<7} {e.value:8.4f} {e.se:8.4f} [{e.lo:7.4f},{e.hi:7.4f}] {e.ess:7.0f}"
        if truth is not None:
            s += f" {e.value - truth:+8.4f}  {'yes' if e.lo <= truth <= e.hi else 'NO'}"
        lines.append(s)
    return "\n".join(lines)
