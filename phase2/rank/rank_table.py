#!/usr/bin/env python3
"""#91 descriptive tables on round-1 input feedback: click rate by user rank, and how much item appeal decides the
click at each rank (cross-fit over users). Not a decision test (PREREG.md); the time-split test is eval_rank.py.

    python phase2/rank/rank_table.py data/round-1/phase-2-round-1-input/feedback.jsonl

rank r = the user's earlier events (slates shown), ordered by (timestamp, event_id).
"""
import json
import sys

import numpy as np


def load(path):
    ev = [json.loads(l) for l in open(path, encoding="utf-8")]
    ev.sort(key=lambda d: (d["timestamp"], str(d["event_id"])))
    users = {}
    rank = np.empty(len(ev), np.int64)
    for k, d in enumerate(ev):
        rank[k] = users.get(d["user_id"], 0)
        users[d["user_id"]] = rank[k] + 1
    items = sorted({i for d in ev for i in d["displayed_items"]})
    ix = {k: j for j, k in enumerate(items)}
    K = max(len(d["displayed_items"]) for d in ev)
    S = np.full((len(ev), K), -1, np.int64)
    y = np.full(len(ev), -1, np.int64)                  # slot of the clicked item, -1 = no click
    for r, d in enumerate(ev):
        for c, i in enumerate(d["displayed_items"]):
            S[r, c] = ix[i]
        if d["clicked_item"] is not None and d["clicked_item"] in d["displayed_items"]:
            y[r] = d["displayed_items"].index(d["clicked_item"])
    u = np.array([d["user_id"] for d in ev])
    return S, y, rank, u, len(items)


def ctr(S, y, mask, n, k=10.0):
    imp = np.bincount(S[mask][S[mask] >= 0], minlength=n).astype(float)
    m = mask & (y >= 0)
    cl = np.bincount(S[m, y[m]], minlength=n).astype(float)
    p0 = cl.sum() / max(imp.sum(), 1)
    return (cl + k * p0) / (imp + k)


def main(path):
    S, y, rank, u, n = load(path)
    N = len(y)
    print(f"{N:,} events, {len(set(u)):,} users, {n:,} items, slate sizes {sorted(set((S >= 0).sum(1)))}, "
          f"rank max {rank.max()}")
    print("\nclick rate by user rank")
    for lo, hi in [(0, 0), (1, 1), (2, 3), (4, 4), (5, 5), (6, 9), (9, 9), (10, 14), (15, 19), (19, 19), (20, 10**9)]:
        m = (rank >= lo) & (rank <= hi)
        if m.any():
            print(f"  rank {lo:>2}-{hi if hi < 10**9 else '+':<3} P(click) {np.mean(y[m] >= 0):.3f}  (n {m.sum():,})")
    # cross-fit: item CTR from the other user folds, slate_acc on clicked full slates
    rng = np.random.default_rng(0)
    uk, ui = np.unique(u, return_inverse=True)
    fold = rng.permutation(len(uk))[ui] % 5
    full = (S >= 0).all(1)
    sc = np.zeros(S.shape)
    for f in range(5):
        c = ctr(S, y, fold != f, n)
        sel = fold == f
        sc[sel] = c[np.maximum(S[sel], 0)]
    sc = sc + 1e-9 * rng.random(sc.shape)
    hit = sc.argmax(1) == y
    print(f"\nslate_acc of cross-fit item CTR on clicked full slates (chance {1 / S.shape[1]:.3f})")
    for lo, hi in [(0, 1), (2, 5), (6, 9), (10, 19), (20, 10**9)]:
        m = (rank >= lo) & (rank <= hi) & (y >= 0) & full
        if m.any():
            a = hit[m].mean()
            print(f"  rank {lo:>2}-{hi if hi < 10**9 else '+':<3} slate_acc {a:.3f}  n {m.sum():>6,}  "
                  f"binomial SE {np.sqrt(a * (1 - a) / m.sum()):.3f}")
    clicks = y >= 0
    print(f"\nshare of clicks at rank 0-5: {np.mean(rank[clicks] <= 5):.2f}")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "data/round-1/phase-2-round-1-input/feedback.jsonl")
