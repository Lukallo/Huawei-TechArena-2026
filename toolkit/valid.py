"""Validation harness: the Phase 1 gate (ops standards/EXPERIMENTS.md), made fast enough to run by hand on site.

    pre-register -> select / confirm halves -> group bootstrap P -> paired control -> noise cost -> verdict

Everything is metric-agnostic. Built-in metrics: global AUC (weighted, tie-correct), logloss, and per-group
ranking metrics (NDCG@k, hit@k, MRR) for slate / recommendation outputs. Only numpy is required.

Typical use (candidate = the change, base = paired control: same pipeline and seed, change off):

    from toolkit.valid import preregister, gate
    preregister("ledger.jsonl", "L22 taxonomy column", settings={"w": 0.015}, metric="auc", rule="P>=0.85 both halves")
    v = gate(y, base_pred, cand_pred, groups=user_id, metric="auc", ledger="ledger.jsonl", name="L22 taxonomy column")
    print(v["verdict"], v["summary"])

Bootstrap resamples GROUPS (users / sessions / events), not rows: rows inside a group are correlated,
and row bootstraps overstate confidence.
"""
from __future__ import annotations

import hashlib
import json
import os
import time
from typing import Callable, Optional, Union

import numpy as np

# ---------------------------------------------------------------------------------------------- metrics


def _group_index(groups):
    _, inv = np.unique(np.asarray(groups), return_inverse=True)
    return inv, int(inv.max()) + 1


class AUC:
    """Weighted global ROC AUC. Sort once; each bootstrap draw is O(n). Ties count 1/2."""

    higher_is_better = True

    def __init__(self, y, pred):
        o = np.argsort(pred, kind="mergesort")
        self.y = np.asarray(y)[o].astype(bool)
        s = np.asarray(pred)[o]
        # tie blocks
        self.block = np.concatenate([[0], np.cumsum(s[1:] != s[:-1])])
        self.order = o

    def __call__(self, w=None):
        y = self.y
        w = np.ones(len(y)) if w is None else np.asarray(w, float)[self.order]
        wp = np.where(y, w, 0.0)
        wn = np.where(y, 0.0, w)
        nb = self.block[-1] + 1
        P = np.bincount(self.block, wp, nb)
        N = np.bincount(self.block, wn, nb)
        below = np.cumsum(N) - N
        tot_p, tot_n = P.sum(), N.sum()
        if tot_p == 0 or tot_n == 0:
            return np.nan
        return float((P * (below + 0.5 * N)).sum() / (tot_p * tot_n))


class LogLoss:
    higher_is_better = False

    def __init__(self, y, pred, eps=1e-7):
        p = np.clip(np.asarray(pred, float), eps, 1 - eps)
        y = np.asarray(y, float)
        self.l = -(y * np.log(p) + (1 - y) * np.log(1 - p))

    def __call__(self, w=None):
        return float(self.l.mean() if w is None else (self.l * w).sum() / w.sum())


class GroupRank:
    """Per-group ranking metric averaged over groups that have >=1 positive.
    kind: 'ndcg@k', 'hit@k', 'mrr'. Rows are items shown to a group (user / slate)."""

    higher_is_better = True

    def __init__(self, y, pred, groups, kind="ndcg@10"):
        g, G = _group_index(groups)
        y = np.asarray(y, float)
        o = np.lexsort((-np.asarray(pred, float), g))
        g, y = g[o], y[o]
        start = np.r_[0, np.flatnonzero(np.diff(g)) + 1]
        rank = np.arange(len(g)) - np.repeat(start, np.diff(np.r_[start, len(g)]))  # 0-based within group
        name, _, k = kind.partition("@")
        k = int(k) if k else 10**9
        if name == "ndcg":
            gain = y * (rank < k) / np.log2(rank + 2)
            # ideal DCG: all positives ranked first (binary relevance)
            npos = np.bincount(g, y, G)
            ideal = np.array([(1 / np.log2(np.arange(min(int(n), k)) + 2)).sum() for n in npos])
            val = np.bincount(g, gain, G) / np.where(ideal > 0, ideal, 1)
        elif name == "hit":
            val = (np.bincount(g, y * (rank < k), G) > 0).astype(float)
        elif name == "mrr":
            rr = np.where(y > 0, 1.0 / (rank + 1), 0.0)
            val = np.zeros(G)
            np.maximum.at(val, g, rr)
        else:
            raise ValueError(kind)
        self.val = val
        self.has_pos = np.bincount(g, y, G) > 0

    def __call__(self, wg=None):  # weights are PER GROUP here
        m = self.has_pos
        w = np.ones(len(self.val)) if wg is None else np.asarray(wg, float)
        return float((self.val * w)[m].sum() / max(w[m].sum(), 1e-12))


def make_metric(metric: Union[str, Callable], y, pred, groups=None):
    if callable(metric):
        return metric(y, pred)
    if metric == "auc":
        return AUC(y, pred)
    if metric == "logloss":
        return LogLoss(y, pred)
    return GroupRank(y, pred, groups, metric)


# ---------------------------------------------------------------------------------------------- splits


def halves(groups, seed: int = 20261114) -> np.ndarray:
    """Deterministic select(0) / confirm(1) split BY GROUP (hash of the group id, stable across machines)."""
    u, inv = np.unique(np.asarray(groups).astype(str), return_inverse=True)
    h = np.array([int(hashlib.md5(f"{seed}:{x}".encode()).hexdigest()[:8], 16) & 1 for x in u], dtype=np.int8)
    return h[inv]


def time_cut(t, frac: float = 0.8):
    """Boolean train mask: rows before the `frac` quantile of time. Mimic the venue's train→test gap."""
    t = np.asarray(t)
    return t < np.quantile(t, frac)


# ---------------------------------------------------------------------------------------------- bootstrap


def paired_bootstrap(y, base, cand, groups, metric="auc", n_boot: int = 400, seed: int = 0, mask=None) -> dict:
    """Group (Poisson) bootstrap of delta = metric(cand) - metric(base), sign-adjusted so >0 is better."""
    y, base, cand, groups = map(np.asarray, (y, base, cand, groups))
    if mask is not None:
        y, base, cand, groups = y[mask], base[mask], cand[mask], groups[mask]
    g, G = _group_index(groups)
    mb = make_metric(metric, y, base, groups)
    mc = make_metric(metric, y, cand, groups)
    sign = 1.0 if mb.higher_is_better else -1.0
    per_group = isinstance(mb, GroupRank)
    point = sign * (mc() - mb())
    rng = np.random.default_rng(seed)
    d = np.empty(n_boot)
    for b in range(n_boot):
        wg = rng.poisson(1.0, G).astype(float)
        if per_group:
            d[b] = sign * (mc(wg) - mb(wg))
        else:
            w = wg[g]
            d[b] = sign * (mc(w) - mb(w))
    d = d[np.isfinite(d)]
    return {
        "delta": point,
        "se": float(d.std(ddof=1)) if len(d) > 1 else np.nan,
        "p_better": float((d > 0).mean()) if len(d) else np.nan,
        "ci90": [float(np.quantile(d, 0.05)), float(np.quantile(d, 0.95))] if len(d) else [np.nan, np.nan],
        "base": float(mb()),
        "cand": float(mc()),
        "n_rows": int(len(y)),
        "n_groups": int(G),
    }


# ---------------------------------------------------------------------------------------------- noise cost


def noise_cost(y, base, column, groups, weights=(0.005, 0.01, 0.02, 0.04), metric="auc", n_perm: int = 5,
               seed: int = 0, combine: Optional[Callable] = None) -> dict:
    """Cost of adding an UNINFORMATIVE column at weight g: shuffle `column` WITHIN groups, add it, measure the loss.
    Fits loss ≈ k·g². The gate demands net gain ≥ 2× this cost at the chosen weight.
    combine(base, col, g) defaults to base + g·zscore(col) (score space)."""
    y, base, column, groups = map(np.asarray, (y, base, column, groups))
    g_idx, _ = _group_index(groups)
    z = (column - column.mean()) / (column.std() + 1e-12)
    combine = combine or (lambda b, c, w: b + w * c)
    m0 = make_metric(metric, y, base, groups)
    sign = 1.0 if m0.higher_is_better else -1.0
    rng = np.random.default_rng(seed)
    order = np.argsort(g_idx, kind="stable")
    bounds = np.r_[0, np.flatnonzero(np.diff(g_idx[order])) + 1, len(order)]
    losses = {}
    for w in weights:
        ls = []
        for _ in range(n_perm):
            perm = order.copy()
            for a, b in zip(bounds[:-1], bounds[1:]):  # within-group shuffle
                if b - a > 1:
                    perm[a:b] = rng.permutation(order[a:b])
            zs = np.empty_like(z)
            zs[order] = z[perm]
            ls.append(sign * (m0() - make_metric(metric, y, combine(base, zs, w), groups)()))
        losses[w] = float(np.mean(ls))
    ws = np.array(list(losses)); L = np.array(list(losses.values()))
    k = float((L * ws**2).sum() / (ws**4).sum())
    return {"loss_by_weight": losses, "k": k, "cost": lambda g: k * g * g}


# ---------------------------------------------------------------------------------------------- ledger + gate


def preregister(ledger: str, name: str, settings: dict, metric: str, rule: str = "P>=0.85 on select AND confirm; net>=2x noise",
                note: str = "") -> dict:
    """Append the pre-registration BEFORE looking at any result. gate() refuses unregistered names if ledger is given."""
    e = {"type": "prereg", "t": time.strftime("%Y-%m-%dT%H:%M:%S"), "name": name, "settings": settings,
         "metric": metric, "rule": rule, "note": note}
    with open(ledger, "a") as f:
        f.write(json.dumps(e) + "\n")
    return e


def _registered(ledger: str, name: str) -> Optional[dict]:
    if not os.path.exists(ledger):
        return None
    last = None
    for line in open(ledger):
        e = json.loads(line)
        if e.get("type") == "prereg" and e.get("name") == name:
            last = e
    return last


def gate(y, base, cand, groups, metric="auc", p_min: float = 0.85, noise: Optional[float] = None,
         ledger: Optional[str] = None, name: str = "", n_boot: int = 400, seed: int = 20261114) -> dict:
    """Select / confirm gate. PASS only if both halves have P(better) ≥ p_min and the full delta ≥ 2×noise.
    `noise`: measured noise cost at the chosen weight (noise_cost(...)['cost'](g)); 0 if the change adds no column."""
    if ledger:
        reg = _registered(ledger, name)
        if reg is None:
            raise RuntimeError(f"'{name}' is not pre-registered in {ledger}. Register BEFORE reading results.")
    h = halves(groups, seed)
    sel = paired_bootstrap(y, base, cand, groups, metric, n_boot, seed, mask=h == 0)
    con = paired_bootstrap(y, base, cand, groups, metric, n_boot, seed + 1, mask=h == 1)
    full = paired_bootstrap(y, base, cand, groups, metric, n_boot, seed + 2)
    reasons = []
    if not sel["p_better"] >= p_min:
        reasons.append(f"select P={sel['p_better']:.2f}<{p_min}")
    if not con["p_better"] >= p_min:
        reasons.append(f"confirm P={con['p_better']:.2f}<{p_min}")
    if noise is not None and full["delta"] < 2 * noise:
        reasons.append(f"delta {full['delta']:.2e} < 2x noise {noise:.2e}")
    verdict = "PASS" if not reasons else "FAIL"
    summary = (f"{name or 'change'} [{metric}] Δ={full['delta']:+.2e} (90% {full['ci90'][0]:+.1e}..{full['ci90'][1]:+.1e}); "
               f"select Δ={sel['delta']:+.2e} P={sel['p_better']:.2f}; confirm Δ={con['delta']:+.2e} P={con['p_better']:.2f}"
               + (f"; noise={noise:.1e}" if noise is not None else "") + f" → {verdict}"
               + (f" ({'; '.join(reasons)})" if reasons else ""))
    out = {"verdict": verdict, "summary": summary, "select": sel, "confirm": con, "full": full, "reasons": reasons}
    if ledger:
        with open(ledger, "a") as f:
            f.write(json.dumps({"type": "result", "t": time.strftime("%Y-%m-%dT%H:%M:%S"), "name": name,
                                "verdict": verdict, "summary": summary}) + "\n")
    return out


def transfer_estimate(local_delta: float, family: str) -> float:
    """Phase 1 transfer factors (EXPERIMENTS.md): expected external gain from a local gain, by family of change.
    Re-fit these from the first on-site leaderboard reads; these are priors only."""
    f = {"val_backed": 0.9, "within_group_rerank": 0.35, "later_cut_only": 0.0}[family]
    return f * local_delta
