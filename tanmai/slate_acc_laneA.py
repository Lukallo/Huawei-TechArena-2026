#!/usr/bin/env python3
"""#72 follow-up (Adarsh's #69 question): does lane A's FULL model beat smoothed item CTR on held-out slates?

  python tanmai/slate_acc_laneA.py HISTORY_PARQUET [--holdout 0.2] [--prior 20] [--boot 200]

HISTORY_PARQUET = prepare.py's market history of the round (event_id, user_id, item_id, timestamp, clicked; dense ids):
  python venue/solution/prepare.py data/round-1/phase-2-round-1-input /tmp/m1 /tmp/x1  ->  /tmp/m1/history.parquet
Same split and metric as phase2/offer/two_pass.py: the last 20 % of clicked events by time are held out, histories are
the user's last 20 clicks before the cut, slate_acc = share of held-out clicked events (with history) where the clicked
item has the top score in its own slate. Ties are broken at random. SE and the paired difference use a user bootstrap.
Lane A is fitted with venue_offer.fit_model (the submission's own training) on every event before the cut.
"""
import argparse
import os
import sys
import time

import numpy as np
import polars as pl

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
for p in ("phase2/offer", "venue/agents", ""):
    sys.path.insert(0, os.path.join(REPO, p))
import two_pass                                    # noqa: E402  (split helpers + the SVD-12 anchor)
import venue_offer                                 # noqa: E402


def top_hit(z, cpos, rng):
    """1 where the clicked column has the top score, ties broken at random."""
    z = np.where(np.isfinite(z), z, -np.inf) + rng.random(z.shape) * 1e-9
    return (z.argmax(1) == cpos).astype(float)


def boot(users, cols, n=200, seed=0):
    """User-bootstrap SE of the mean of each column (same resample for all, so differences are paired)."""
    rng = np.random.default_rng(seed)
    uu, inv = np.unique(users, return_inverse=True)
    sums = np.stack([np.bincount(inv, weights=c, minlength=len(uu)) for c in cols], 1)
    cnt = np.bincount(inv, minlength=len(uu))
    out = []
    for _ in range(n):
        w = np.bincount(rng.integers(0, len(uu), len(uu)), minlength=len(uu))
        out.append((w[:, None] * sums).sum(0) / (w * cnt).sum())
    return np.std(out, axis=0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("history")
    ap.add_argument("--holdout", type=float, default=0.2)
    ap.add_argument("--prior", type=float, default=20.0, help="CTR smoothing: (clicks + prior * mean) / (imps + prior)")
    ap.add_argument("--boot", type=int, default=200)
    a = ap.parse_args()
    t0 = time.time()
    rng = np.random.default_rng(0)
    h = pl.read_parquet(a.history)
    u, i, ts, y = (h[c].to_numpy() for c in ("user_id", "item_id", "timestamp", "clicked"))
    n_users, n_items = int(u.max()) + 1, int(i.max()) + 1

    # held-out clicked slates, exactly as two_pass.py builds them
    ev = h.group_by("event_id", maintain_order=True).agg(
        pl.col("user_id").first(), pl.col("timestamp").first(), pl.col("item_id"), pl.col("clicked"))
    ev = ev.filter(pl.col("clicked").list.sum() > 0)
    S = int(ev["item_id"].list.len().max())
    cand = np.full((ev.height, S), -1, np.int64)
    cpos = np.zeros(ev.height, np.int64)
    for r, (its, cl) in enumerate(zip(ev["item_id"].to_list(), ev["clicked"].to_list())):
        cand[r, :len(its)] = its
        cpos[r] = int(np.argmax(cl))
    eu, et = ev["user_id"].to_numpy(), ev["timestamp"].to_numpy()
    t_cut = np.quantile(et, 1 - a.holdout)
    c = (y == 1) & (ts < t_cut)
    cu, ci, ct = u[c], i[c], ts[c]
    H = two_pass.histories(eu, et, cu, ct, ci)
    keep = (et >= t_cut) & (H >= 0).any(1)
    cand, cpos, H, eu, et = cand[keep], cpos[keep], H[keep], eu[keep], et[keep]
    print(f"held-out clicked slates with history: {len(cand):,} ({len(np.unique(eu)):,} users); cut {int(t_cut)}")

    # baselines from data before the cut
    pre = ts < t_cut
    clk = np.bincount(i[pre & (y == 1)], minlength=n_items).astype(float)
    imp = np.bincount(i[pre], minlength=n_items).astype(float)
    ctr = (clk + a.prior * clk.sum() / imp.sum()) / (imp + a.prior)
    okc = cand >= 0
    pick = lambda v: np.where(okc, v[np.maximum(cand, 0)], -np.inf)  # noqa: E731
    V12, _ = two_pass.svd_vectors(cu, ci, n_users, n_items, 12, 0.5, 0.5)
    q = (V12[np.maximum(H, 0)] * (H >= 0)[..., None]).sum(1) / np.maximum((H >= 0).sum(1, keepdims=True), 1)
    taste = np.where(okc, np.einsum("nd,nkd->nk", q, V12[np.maximum(cand, 0)]), -np.inf)

    # lane A, trained the way the submission trains, on every event before the cut
    hist_fit = h.filter(pl.col("timestamp") < t_cut)
    m = venue_offer.fit_model(hist_fit, [], n_items)
    hs = [[(int(it), int(t), 1) for it, t in zip(row[row >= 0], tt)]  # last-20 clicks, oldest first (= H)
          for row, tt in zip(H, two_pass_hist_ts(eu, et, cu, ct))]
    lane = m.score(hs, cand)

    rows = {"popularity (fit clicks)": top_hit(pick(clk), cpos, rng),
            f"CTR, smoothed (prior {a.prior:g})": top_hit(pick(ctr), cpos, rng),
            "lane A SVD-12 taste only": top_hit(taste, cpos, rng),
            "lane A full model": top_hit(lane, cpos, rng)}
    names = list(rows)
    lane_hit, ctr_hit = rows["lane A full model"], rows[names[1]]
    se = boot(eu, [rows[k] for k in names] + [lane_hit - ctr_hit], a.boot)
    print(f"\n| scorer | slate_acc (n={len(cand):,}) |\n|---|---|")
    print(f"| chance | {np.mean(1 / okc.sum(1)):.3f} |")
    for k, s in zip(names, se):
        print(f"| {k} | {rows[k].mean():.4f} ± {s:.4f} |")
    d = (lane_hit - ctr_hit).mean()
    print(f"\nlane A full - CTR: {d:+.4f} ± {se[-1]:.4f} (z {d / se[-1]:+.1f}); "
          f"** if |z| >= 2. Done in {time.time() - t0:.0f}s")


def two_pass_hist_ts(ev_user, ev_ts, cu, ct):
    """Click timestamps matching two_pass.histories row by row (same order, padding dropped)."""
    o = np.lexsort((ct, cu))
    cu, ct = cu[o], ct[o]
    out = []
    starts = np.searchsorted(cu, ev_user, "left")
    for e in range(len(ev_user)):
        s = starts[e]
        b = s + np.searchsorted(ct[s:np.searchsorted(cu, ev_user[e], "right")], ev_ts[e], "left")
        out.append(ct[max(s, b - two_pass.HL):b])
    return out


if __name__ == "__main__":
    main()
