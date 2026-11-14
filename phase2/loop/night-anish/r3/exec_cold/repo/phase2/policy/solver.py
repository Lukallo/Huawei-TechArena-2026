"""Per-item-cap assignment solver (red-team item 12): one offer per user, maximising the total value, with at most
cap[i] users offered item i.

    items, info = solve(values, cand, cap)          # values/cand (n, k); cap scalar, (n_items,) array or dict
    items = policy(scores, cand, rival_p, cap=500)  # phase2/INTERFACE.md policy() with a cap knob

Why: the market rewards an offer the user picks over the rivals' offers. If everyone (rivals included) pushes the
same few items, spreading our offers can win more (crowding, collisions), and an on-site "constraint" may be an
exposure or stock cap per item. The value matrix decides what "good" means (p(click), MNL expected credit, ...).

Method (no LP library needed; 100k users x 50 candidates in ~1.5 s on one core):
  1. Forward auction (Bertsekas) with cap[i] identical slots per item and a "no offer" dummy. Unassigned users
     bid for their best item at price + (best - second best adjusted value) + eps; each item keeps its cap highest
     bids; the lowest kept bid is the price a newcomer must beat. Vectorised over all bidders per round. The total
     value is within n * eps of the optimum (eps = eps_rel x value range; default 1e-4).
  2. Users the auction leaves without an offer (priced out, or the max_s budget ran out) take their best candidate
     that still has room; if none has room they keep their unconstrained best (cap overflow, counted in info), or
     get -1 with strict=True (the caller's fallback).
  3. A cheap improvement pass moves users to a better candidate with room, if any is left.
test_policy.py checks against scipy's LP optimum on small cases (gap ~0%) and the 100k x 50 timing.
"""
from __future__ import annotations

import time

import numpy as np


def _caps(cap, items_seen, n_items=None):
    """cap -> dense array over item ids 0..max (np.inf = no cap)."""
    m = int(max(items_seen.max(initial=-1), (n_items or 0) - 1)) + 1
    if np.isscalar(cap):
        return np.full(m, float(cap))
    if isinstance(cap, dict):
        c = np.full(m, np.inf)
        for i, v in cap.items():
            if 0 <= int(i) < m:
                c[int(i)] = float(v)
        return c
    c = np.asarray(cap, np.float64)
    if len(c) < m:
        c = np.r_[c, np.full(m - len(c), np.inf)]
    return c


def solve(values, cand, cap, *, eps_rel=1e-4, max_s=8.0, strict=False, n_items=None):
    """values (n, k) float (-inf / nan = not allowed), cand (n, k) item ids (-1 = padding). Returns (items (n,),
    info dict: objective, unconstrained objective, overflow users, auction rounds, finished, seconds).
    eps_rel: auction step as a fraction of the value range (gap to the optimum <= n * eps). max_s: time budget of
    the auction; users still unassigned then are placed greedily (best candidate with room)."""
    t0 = time.monotonic()
    V = np.asarray(values, np.float64).copy()
    C = np.asarray(cand, np.int64)
    n, k = V.shape
    V[~np.isfinite(V) | (C < 0)] = -np.inf
    has = np.isfinite(V).any(1)
    Cs = np.where(C >= 0, C, 0)
    cap_a = _caps(cap, C[C >= 0], n_items)
    j0 = np.argmax(V, 1)
    free_obj = float(V[np.arange(n), j0][has].sum())
    fin = V[np.isfinite(V)]
    span = float(fin.max() - fin.min()) if fin.size else 1.0
    hold, rounds, finished = _auction(V, Cs, cap_a, has, eps_rel * max(span, 1e-12), max_s)
    item = np.where(hold >= 0, Cs[np.arange(n), np.maximum(hold, 0)], -1)
    val = np.where(hold >= 0, V[np.arange(n), np.maximum(hold, 0)], 0.0)
    left = cap_a - np.bincount(item[item >= 0], minlength=len(cap_a))
    disp = np.flatnonzero((item < 0) & has)
    overflow = 0
    # users the auction left without an offer (priced out of every candidate, or out of time): best candidate with
    # room, largest unconstrained value first; else overflow (their unconstrained best) or -1 when strict
    for u in disp[np.argsort(-V[disp, j0[disp]], kind="stable")]:
        done = False
        for jj in np.argsort(-V[u], kind="stable"):
            if not np.isfinite(V[u, jj]):
                break
            if left[C[u, jj]] >= 1:
                left[C[u, jj]] -= 1
                item[u], val[u] = C[u, jj], V[u, jj]
                done = True
                break
        if not done:
            overflow += 1
            item[u], val[u] = (-1, 0.0) if strict else (C[u, j0[u]], V[u, j0[u]])
    item[~has] = -1
    moved = _improve(V, C, item, val, cap_a)
    cnt = np.bincount(item[item >= 0], minlength=len(cap_a))
    info = dict(objective=float(val[has & (item >= 0)].sum()), free_objective=free_obj, overflow=int(overflow),
                over_cap_items=int((cnt > cap_a).sum()), unplaced_after_auction=int(len(disp)),
                improved=int(moved), rounds=int(rounds), finished=bool(finished),
                seconds=round(time.monotonic() - t0, 3))
    return item, info


def _auction(V, C, cap_a, has, eps, max_s=8.0, max_rounds=100000):
    """Forward auction for one offer per user, cap_a[i] slots per item (inf = unlimited). V (n,k) values with -inf
    for disallowed, C (n,k) item ids >= 0. Returns (j (n,) candidate index or -1, rounds, finished). Gap to the
    optimum <= n * eps (Bertsekas). A 'no offer' dummy with a very low value always exists, so it terminates."""
    n, k = V.shape
    fin = V[np.isfinite(V)]
    lo, hi = (fin.min(), fin.max()) if fin.size else (0.0, 1.0)
    dummy = lo - 2 * (hi - lo) - 1.0
    m = len(cap_a)
    capped = np.isfinite(cap_a)
    price = np.zeros(m)
    hold = np.full(n, -1)                  # candidate index held
    bid_of = np.zeros(n)
    item_of = np.full(n, -1)
    U = np.flatnonzero(has)
    t0 = time.monotonic()
    rounds = 0
    rows_all = np.arange(n)
    while len(U) and rounds < max_rounds and time.monotonic() - t0 < max_s:
        rounds += 1
        adj = V[U] - price[C[U]]
        j1 = np.argmax(adj, 1)
        w1 = adj[np.arange(len(U)), j1]
        a2 = adj.copy()
        a2[np.arange(len(U)), j1] = -np.inf
        # second best over a DIFFERENT item (a row may list the same item twice)
        a2[C[U] == C[U, j1][:, None]] = -np.inf
        w2 = np.maximum(a2.max(1), dummy)
        drop = w1 <= dummy
        if drop.any():                      # priced out of every candidate: no offer
            U = U[~drop]; j1 = j1[~drop]; w1 = w1[~drop]; w2 = w2[~drop]
            if not len(U):
                break
        it = C[U, j1]
        bid = price[it] + (w1 - w2) + eps
        # uncapped items: accept at once
        unc = ~capped[it]
        if unc.any():
            uu = U[unc]
            hold[uu], item_of[uu], bid_of[uu] = j1[unc], it[unc], bid[unc]
        cp = ~unc
        if not cp.any():
            U = U[:0]
            continue
        bu, bj, bi, bb = U[cp], j1[cp], it[cp], bid[cp]
        touched = np.unique(bi)
        hmask = (item_of >= 0) & np.isin(item_of, touched)
        hu = np.flatnonzero(hmask)
        pu = np.r_[hu, bu]
        pi = np.r_[item_of[hu], bi]
        pb = np.r_[bid_of[hu], bb]
        pj = np.r_[hold[hu], bj]
        o = np.lexsort((-pb, pi))
        pu, pi, pb, pj = pu[o], pi[o], pb[o], pj[o]
        start = np.r_[0, np.flatnonzero(np.diff(pi)) + 1]
        rank = np.arange(len(pi)) - np.repeat(start, np.diff(np.r_[start, len(pi)]))
        keep = rank < cap_a[pi]
        hold[pu[~keep]], item_of[pu[~keep]] = -1, -1
        hold[pu[keep]], item_of[pu[keep]], bid_of[pu[keep]] = pj[keep], pi[keep], pb[keep]
        # new price of each touched item: lowest kept bid if full, else 0
        cnt = np.bincount(pi[keep], minlength=m)[touched]
        minb = np.full(m, np.inf)
        np.minimum.at(minb, pi[keep], pb[keep])
        price[touched] = np.where(cnt >= cap_a[touched], minb[touched], 0.0)
        U = pu[~keep]
    return hold, rounds, len(U) == 0


def _improve(V, C, item, val, cap_a, passes=5):
    """Prices can overshoot and leave room on items users prefer. Move users (largest gain first) to their best
    candidate that still has room, while it raises their value. Each move frees a slot on the old item, so repeat.
    In place on item / val; returns the number of moves. Never breaks a cap."""
    n = len(item)
    Cs = np.where(C >= 0, C, 0)
    moves = 0
    for _ in range(passes):
        cnt = np.bincount(item[item >= 0], minlength=len(cap_a)).astype(float)
        room = (cap_a - cnt) >= 1
        alt = np.where(room[Cs] & (C >= 0), V, -np.inf)
        j = np.argmax(alt, 1)
        best_alt = alt[np.arange(n), j]
        with np.errstate(invalid="ignore"):
            gain = np.where(np.isfinite(best_alt), best_alt - np.where(item >= 0, val, -np.inf), -np.inf)
        cand_u = np.flatnonzero(gain > 1e-12)
        if not len(cand_u):
            break
        left = cap_a - cnt
        n_moves = 0
        for u in cand_u[np.argsort(-gain[cand_u], kind="stable")]:
            best_j, best_v = -1, val[u] if item[u] >= 0 else -np.inf
            for jj in np.argsort(-V[u], kind="stable"):
                if V[u, jj] <= best_v + 1e-12:
                    break
                if left[C[u, jj]] >= 1 and C[u, jj] != item[u]:
                    best_j = jj
                    break
            if best_j < 0:
                continue
            if item[u] >= 0:
                left[item[u]] += 1
            item[u], val[u] = C[u, best_j], V[u, best_j]
            left[item[u]] -= 1
            n_moves += 1
        moves += n_moves
        if not n_moves:
            break
    return moves


def policy(scores, cand, rival_p=None, *, cap=np.inf, lam=0.5, strict=False, n_items=None, return_info=False):
    """phase2/INTERFACE.md policy() with a per-item cap: value = score * (1 - lam * rival_p) (offerlib's penalty
    rule; rival_p None = plain scores), then solve(). cap=inf gives exactly the argmax of the value."""
    v = np.asarray(scores, np.float64)
    if rival_p is not None:
        v = v * (1.0 - lam * np.asarray(rival_p, np.float64))
    if np.isscalar(cap) and not np.isfinite(cap):
        V = np.where(np.isfinite(v) & (np.asarray(cand) >= 0), v, -np.inf)
        j = np.argmax(V, 1)
        out = np.where(np.isfinite(V).any(1), np.asarray(cand)[np.arange(len(V)), j], -1)
        return (out, dict(objective=float(V[np.arange(len(V)), j][out >= 0].sum()))) if return_info else out
    items, info = solve(v, cand, cap, strict=strict, n_items=n_items)
    return (items, info) if return_info else items


def cap_from_share(n_users, share):
    """Uniform cap so that no item gets more than `share` of the users (e.g. 0.05 -> at most 5% each)."""
    return max(1, int(np.ceil(share * n_users)))
