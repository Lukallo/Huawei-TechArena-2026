#!/usr/bin/env python3
"""Lane A LightGBM settings on top of #120 (PREREG.md in this folder). Analysis only: nothing in phase2/offer or venue/
is changed; offer.py here is a read-only copy from luka/short-fixed-rounds (PR #120).

  python phase2/probes/2026-11-14_tanmai-gbdt-params/probe.py /tmp/m1/history.parquet --split A --seed 0
"""
import argparse
import os
import sys
import time

import numpy as np
import polars as pl

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(os.path.dirname(HERE)))
sys.path[:0] = [HERE, os.path.join(REPO, "phase2/offer"), REPO]   # HERE first: Luka's offer.py wins
import offer                                     # noqa: E402
import two_pass                                  # noqa: E402

assert "short_fixed_rounds" in open(offer.__file__).read(), offer.__file__
BASE = dict(num_leaves=31, min_data_in_leaf=200, learning_rate=0.05, feature_fraction=0.8)
N_FIX = 100
VARIANTS = {"base": ({}, N_FIX, 1),
            "V1 leaves15": ({"num_leaves": 15}, N_FIX, 1),
            "V2 leaves63": ({"num_leaves": 63}, N_FIX, 1),
            "V3 minleaf800": ({"min_data_in_leaf": 800}, N_FIX, 1),
            "V4 l2_30": ({"lambda_l2": 30}, N_FIX, 1),
            "V5 lr.025x200": ({"learning_rate": 0.025}, 2 * N_FIX, 1),
            "V6 bag3": ({}, N_FIX, 3)}
DAY = 86400
T0 = 1736121600          # 2025-01-06 00:00 UTC, first feedback day


def rows_from(hist, n_items):
    """venue_offer.fit_model's row building (last-20 as-of click histories from the history's own clicks)."""
    hist = hist.sort(["timestamp", "event_id", "item_id"])
    ev = hist.group_by("event_id", maintain_order=True).agg(pl.col("user_id").first(), pl.col("timestamp").first())
    emap = {e: k for k, e in enumerate(ev["event_id"].to_list())}
    ev_user, ev_ts = ev["user_id"].to_numpy(), ev["timestamp"].to_numpy()
    cl = hist.filter(pl.col("clicked") == 1)
    cmap = dict(zip(cl["event_id"].to_list(), cl["item_id"].to_list()))
    clk, hi, ht, ptr = {}, [], [], [0]
    for e, u, t in zip(ev["event_id"].to_list(), ev_user, ev_ts):
        h = clk.get(u, [])[-20:]
        hi += [x[0] for x in h]
        ht += [x[1] for x in h]
        ptr.append(len(hi))
        if e in cmap:
            clk.setdefault(u, []).append((cmap[e], int(t)))
    return offer.Rows(np.array([emap[e] for e in hist["event_id"].to_list()]), hist["item_id"].to_numpy(),
                      hist["clicked"].to_numpy().astype(np.int8), ev_user, ev_ts, np.array(ptr),
                      np.array(hi, np.int64), np.array(ht, np.int64), int(ev_user.max()) + 1, n_items)


def slate_auc(z, cpos):
    """Per clicked slate: share of the other shown items scored below the clicked one (ties 0.5)."""
    zc = z[np.arange(len(z)), cpos][:, None]
    other = np.isfinite(z)
    other[np.arange(len(z)), cpos] = False
    win = ((zc > z) + 0.5 * (zc == z)) * other
    return win.sum(1) / np.maximum(other.sum(1), 1), other.any(1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("history")
    ap.add_argument("--split", choices=["A", "B"], required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--boot", type=int, default=300)
    a = ap.parse_args()
    t_start = time.time()
    h = pl.read_parquet(a.history)
    u, i, ts, y = (h[c].to_numpy() for c in ("user_id", "item_id", "timestamp", "clicked"))
    n_items = int(i.max()) + 1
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
    if a.split == "A":
        t_cut, t_stop = np.quantile(et, 0.8), np.inf
    else:
        t_cut, t_stop = T0 + DAY, T0 + 2 * DAY
    c = (y == 1) & (ts < t_cut)
    cu, ci, ct = u[c], i[c], ts[c]
    H = two_pass.histories(eu, et, cu, ct, ci)
    keep = (et >= t_cut) & (et < t_stop) & (H >= 0).any(1)
    cand, cpos, H, eu, et = cand[keep], cpos[keep], H[keep], eu[keep], et[keep]
    hs = []
    for row, e_u, e_t in zip(H, eu, et):
        m = (cu == e_u) & (ct < e_t)
        tt = np.sort(ct[m])[-two_pass.HL:]
        hs.append([(int(it), int(t), 1) for it, t in zip(row[row >= 0], tt)])
    rows = rows_from(h.filter(pl.col("timestamp") < t_cut), n_items)
    print(f"split {a.split} seed {a.seed}: {len(cand):,} held-out clicked slates, {len(np.unique(eu)):,} users",
          flush=True)

    rng = np.random.default_rng(a.seed)
    res = {}
    for name, (chg, nfix, bag) in VARIANTS.items():
        m = offer.OfferModel(max_rounds=3000, device="cpu", seed=a.seed, short_fixed_rounds=nfix, n_seeds=bag,
                             gbdt_params={**BASE, **chg}).fit(rows)
        z = m.score(hs, cand)
        auc, ok = slate_auc(z, cpos)
        zz = np.where(np.isfinite(z), z, -np.inf) + rng.random(z.shape) * 1e-12
        res[name] = (auc, (zz.argmax(1) == cpos).astype(float), ok)
        print(f"  fitted {name} ({time.time() - t_start:.0f}s)", flush=True)

    ok = res["base"][2]
    uu, inv = np.unique(eu[ok], return_inverse=True)
    bs = np.random.default_rng(1000 + a.seed)
    W = [np.bincount(bs.integers(0, len(uu), len(uu)), minlength=len(uu))[inv] for _ in range(a.boot)]
    se = lambda v: np.std([(w * v).sum() / w.sum() for w in W])  # noqa: E731
    b_auc, b_acc = res["base"][0][ok], res["base"][1][ok]
    print(f"\nsplit {a.split} seed {a.seed}: n={ok.sum():,} | base AUC {b_auc.mean():.4f}, slate_acc {b_acc.mean():.4f}")
    print("| variant | dAUC | z | dslate_acc | z |\n|---|---|---|---|---|")
    for name in list(VARIANTS)[1:]:
        da, dc = res[name][0][ok] - b_auc, res[name][1][ok] - b_acc
        sa, sc = se(da), se(dc)
        print(f"| {name} | {da.mean():+.4f} ± {sa:.4f} | {da.mean() / sa:+.1f} | {dc.mean():+.4f} ± {sc:.4f} | "
              f"{dc.mean() / sc:+.1f} |")
    print(f"done in {time.time() - t_start:.0f}s")


if __name__ == "__main__":
    main()
