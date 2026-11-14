#!/usr/bin/env python3
"""Local marketplace simulator (STATE §3.6): several teams' agents offer items to a simulated listener at once.

UNVERIFIED premise: a second-hand hint says the final is "Competing in the Intelligent Marketplace: Generative
Sequential Recommendation Under Constraints": our agent offers items to a simulated listener, competing with other
teams' agents. Nothing here is the real environment. The listener follows the Phase 1 generator we reverse-engineered
(make_synth.py docstring; facts in STATE §4): isotropic tastes on the unit sphere, MNL choice with a no-click option,
a re-click bonus for recently clicked items, at most one click per step.

Each step: every agent sees the listener's click history (item ids + times; NOT the taste vector) and offers `k`
items within a time budget; the listener chooses one item from the union of offers, or none. The agent whose item
was chosen scores 1 (split if several offered it). Per-decision timeouts give the agent's slot to nothing.

  python rehearsal/marketplace.py [--users 300] [--steps 30] [--k 5] [--budget-ms 50] [--seed 0]

Write your own agent as a class with  offer(user_id, history_items, history_ts, k, catalogue) -> list[item ids]
and add it to AGENTS. Use this to rehearse strategy questions (exploit vs explore, overlap with rivals, latency),
not to tune numbers: the real listener will differ.
"""
from __future__ import annotations

import argparse
import time

import numpy as np

D = 8


class World:
    # defaults = the Phase 1 reverse-engineered generator (make_synth.py: beta 4.7, gamma 0.3, c0 2.8, sigma 0.6)
    def __init__(self, n_users, n_items, seed, beta=4.7, gamma=0.3, c0=2.8, sigma=0.6):
        rng = np.random.default_rng(seed)
        unit = lambda n: (lambda x: x / np.linalg.norm(x, axis=1, keepdims=True))(rng.normal(size=(n, D)))
        self.U, self.V = unit(n_users), unit(n_items)
        self.c = rng.normal(c0, sigma, n_users)          # per-user no-click utility
        self.pop = rng.lognormal(0, 1, n_items)
        self.pop /= self.pop.sum()
        self.beta, self.gamma, self.rng = beta, gamma, rng
        self.hist = [[] for _ in range(n_users)]
        self.hist_t = [[] for _ in range(n_users)]
        # warm-up: a few organic clicks per user so agents have something to start from
        for u in range(n_users):
            for t in range(rng.integers(0, 4)):
                cand = rng.choice(n_items, 10, replace=False, p=self.pop)
                j = self._choose(u, cand)
                if j is not None:
                    self.hist[u].append(int(j)); self.hist_t[u].append(-100 + t)

    def _choose(self, u, items):
        items = np.asarray(items)
        util = self.beta * self.V[items] @ self.U[u] + self.gamma * np.isin(items, self.hist[u][-20:])
        z = np.concatenate([util, [self.c[u]]])
        p = np.exp(z - z.max()); p /= p.sum()
        k = self.rng.choice(len(z), p=p)
        return None if k == len(items) else int(items[k])

    def step(self, u, offers: dict, t):
        union = sorted({i for lst in offers.values() for i in lst})
        if not union:
            return None, {}
        j = self._choose(u, union)
        credit = {}
        if j is not None:
            owners = [a for a, lst in offers.items() if j in lst]
            for a in owners:
                credit[a] = 1.0 / len(owners)
            self.hist[u].append(j); self.hist_t[u].append(t)
        return j, credit


# ---------------------------------------------------------------- example agents (rivals and baselines)

class Random:
    def __init__(self, n_items, seed=1):
        self.n, self.rng = n_items, np.random.default_rng(seed)

    def offer(self, u, h, ht, k, cat):
        return list(self.rng.choice(self.n, k, replace=False))


class Popular:
    """Offers the globally most-clicked items so far (learns online from what it observes)."""
    def __init__(self, n_items):
        self.cnt = np.ones(n_items)

    def observe(self, u, j):
        if j is not None:
            self.cnt[j] += 1

    def offer(self, u, h, ht, k, cat):
        return list(np.argsort(-self.cnt)[:k])


class Recent:
    """Re-offers the user's own recent clicks (exploits the re-click bonus), topped up with popular items."""
    def __init__(self, n_items):
        self.pop = Popular(n_items)

    def observe(self, u, j):
        self.pop.observe(u, j)

    def offer(self, u, h, ht, k, cat):
        out = list(dict.fromkeys(reversed(h)))[:k]
        for i in self.pop.offer(u, h, ht, k * 2, cat):
            if len(out) >= k:
                break
            if i not in out:
                out.append(i)
        return out


class CoClick:
    """Item-item co-click neighbours of the user's history (a cheap collaborative agent; no access to V)."""
    def __init__(self, n_items):
        self.co = {}
        self.pop = Popular(n_items)
        self.last = {}

    def observe(self, u, j):
        self.pop.observe(u, j)
        if j is None:
            return
        for i in self.last.get(u, [])[-5:]:
            self.co.setdefault(i, {}).setdefault(j, 0)
            self.co[i][j] += 1
            self.co.setdefault(j, {}).setdefault(i, 0)
            self.co[j][i] += 1
        self.last.setdefault(u, []).append(j)

    def offer(self, u, h, ht, k, cat):
        sc = {}
        for w, i in enumerate(reversed(h[-10:])):
            for j, c in self.co.get(i, {}).items():
                sc[j] = sc.get(j, 0) + c / (1 + w)
        for i in h[-3:]:
            sc[i] = sc.get(i, 0) + 2.0
        out = [j for j, _ in sorted(sc.items(), key=lambda x: -x[1])[:k]]
        for i in self.pop.offer(u, h, ht, k * 2, cat):
            if len(out) >= k:
                break
            if i not in out:
                out.append(i)
        return out


def run(n_users=300, n_items=2000, steps=30, k=5, budget_ms=50.0, seed=0, agents=None, verbose=True):
    w = World(n_users, n_items, seed)
    agents = agents or {"random": Random(n_items), "popular": Popular(n_items), "recent": Recent(n_items),
                        "coclick": CoClick(n_items)}
    score = {a: 0.0 for a in agents}
    timeouts = {a: 0 for a in agents}
    lat = {a: [] for a in agents}
    noclick = 0
    for t in range(steps):
        for u in range(n_users):
            offers = {}
            for name, ag in agents.items():
                t0 = time.perf_counter()
                o = ag.offer(u, list(w.hist[u]), list(w.hist_t[u]), k, n_items)
                dt = 1000 * (time.perf_counter() - t0)
                lat[name].append(dt)
                if dt > budget_ms:            # too slow: this decision's slot is lost
                    timeouts[name] += 1
                    continue
                offers[name] = [int(i) for i in o[:k]]
            j, credit = w.step(u, offers, t)
            noclick += j is None
            for a, c in credit.items():
                score[a] += c
            for ag in agents.values():
                if hasattr(ag, "observe"):
                    ag.observe(u, j)
    total = n_users * steps
    res = {a: {"click_share": round(score[a] / total, 4), "timeouts": timeouts[a],
               "p95_ms": round(float(np.percentile(lat[a], 95)), 3)} for a in agents}
    res["_no_click_rate"] = round(noclick / total, 4)
    if verbose:
        for a, r in res.items():
            print(f"{a:<14}{r}")
    return res


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--users", type=int, default=300)
    ap.add_argument("--items", type=int, default=2000)
    ap.add_argument("--steps", type=int, default=30)
    ap.add_argument("--k", type=int, default=5)
    ap.add_argument("--budget-ms", type=float, default=50.0)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    run(a.users, a.items, a.steps, a.k, a.budget_ms, a.seed)
