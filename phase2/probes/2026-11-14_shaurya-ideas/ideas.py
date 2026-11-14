#!/usr/bin/env python3
"""Re-offer pick rules vs mode 2 / tie_decay on the round-2 emulation (PREREG.md in this folder).

  python ideas.py ROUND2_INPUT_DIR ROUND1_CATALOG_PARQUET

Scoring is Tanmai's mode3_check.py (tanmai/mode3-check @ 35f400d6), unchanged: history strictly before 12 Jan, test =
clicked pooled slates of 12 and 13 Jan for users with a valid past click, a pick scores iff it is the clicked item,
paired differences with a user bootstrap (1,000, seeds 50 + b). Each idea branch adds one policy_<idea>.py here with
NAME, optional prepare(ctx) and key(item, f, ctx) -> a sortable key (max wins). Anchors: M2, TD, M2 random tie.
"""
import glob
import importlib.util
import math
import os
import sys
from bisect import bisect_left, bisect_right
from collections import defaultdict

import numpy as np
import polars as pl

sys.stdout.reconfigure(encoding="utf-8")
DAY = 86400
T0 = 1736121600                     # 6 Jan 00:00 UTC
CUT = T0 + 6 * DAY                  # history strictly before 12 Jan
DECAY = 0.95
HERE = os.path.dirname(os.path.abspath(__file__))


class Ctx:
    """Everything a policy may use: per-user click / event / skip lists, validity windows, item stats."""

    def __init__(self, fb, cat):
        self.fb = fb
        self.vf = dict(zip(cat["itemID"].to_list(), cat["valid_from"].cast(pl.Int64).to_list()))
        self.vt = dict(zip(cat["itemID"].to_list(), cat["valid_to"].cast(pl.Int64).to_list()))
        pre = fb.filter(pl.col("timestamp") < CUT)
        ev = pre.group_by("event_id").agg(pl.col("user_id").first(), pl.col("timestamp").first())
        self.evts = defaultdict(list)
        for u, t in zip(ev["user_id"].to_list(), ev["timestamp"].to_list()):
            self.evts[u].append(t)
        for u in self.evts:
            self.evts[u].sort()
        c = pre.filter(pl.col("clicked") == 1).sort("timestamp")
        self.clicks = defaultdict(list)
        for u, it, ts in zip(c["user_id"].to_list(), c["itemID"].to_list(), c["timestamp"].to_list()):
            self.clicks[u].append((ts, it))
        s = pre.filter(pl.col("clicked") == 0).sort("timestamp")    # shown, not clicked (pooled slates)
        self.skips = defaultdict(lambda: defaultdict(list))
        for u, it, ts in zip(s["user_id"].to_list(), s["itemID"].to_list(), s["timestamp"].to_list()):
            self.skips[u][it].append(ts)

    def valid(self, it, t):
        return it in self.vf and self.vf[it] <= t < self.vt[it]

    def feats(self, u, t_hist, t_valid):
        """Per valid candidate: cnt, dec (decay-0.95 count as TD), last click time, rej (skips after the last click),
        from history strictly before t_hist; validity at t_valid. Matches mode3_check.pick for t_hist = CUT."""
        ev_ts = self.evts.get(u, [])
        n = bisect_left(ev_ts, t_hist)
        f = {}
        for ts, it in self.clicks.get(u, []):
            if ts >= t_hist:
                break
            if self.valid(it, t_valid):
                d = f.setdefault(it, {"cnt": 0, "dec": 0.0, "last": 0})
                d["cnt"] += 1
                d["dec"] += DECAY ** (n - bisect_right(ev_ts, ts, 0, n))
                d["last"] = ts
        for it, d in f.items():
            sk = self.skips.get(u, {}).get(it, [])
            d["rej"] = bisect_left(sk, t_hist) - bisect_right(sk, d["last"])
        return f

    def item_stats(self, limit, discount=None):
        """Pooled impressions and clicks per item strictly before limit; discount = per-day factor (None = plain)."""
        x = self.fb.filter(pl.col("timestamp") < limit)
        w = (pl.lit(1.0) if discount is None else
             pl.lit(discount) ** ((limit - pl.col("timestamp")).cast(pl.Float64) / DAY))
        g = x.with_columns(w.alias("w")).group_by("itemID").agg(
            pl.col("w").sum().alias("imp"), (pl.col("w") * pl.col("clicked").cast(pl.Float64)).sum().alias("clk"))
        return dict(zip(g["itemID"].to_list(), g["imp"].to_list())), dict(zip(g["itemID"].to_list(), g["clk"].to_list()))


def beta_mom(imp, clk, min_imp):
    """Beta prior (a, b) by method of moments over items with imp >= min_imp, binomial noise removed."""
    I = np.array([imp[k] for k in imp if imp[k] >= min_imp])
    C = np.array([clk[k] for k in imp if imp[k] >= min_imp])
    p = C / I
    m = float(p.mean())
    v_between = float(p.var() - np.mean(m * (1 - m) / I))
    v_between = max(v_between, 1e-6)
    s = max(m * (1 - m) / v_between - 1.0, 1e-3)                     # a + b
    return m * s, (1 - m) * s


def repeat_quality(ctx, lo=None, hi=None, kmax=10, strength=5.0):
    """PREREG2 helper (Benson et al. 2016 style), fitted on data strictly before 12 Jan. Training events: clicked
    pooled events in [lo, hi) whose winner is among the user's as-of valid past clicks.
    Returns f (k -> share the winner is the k-th most recent distinct past click, add-one smoothed, k capped at kmax)
    and q (item -> Beta-smoothed share of wins when it was a candidate; prior mean = global rate, strength 5)."""
    lo = T0 + DAY if lo is None else lo
    hi = CUT if hi is None else hi
    tr = ctx.fb.filter((pl.col("timestamp") >= lo) & (pl.col("timestamp") < hi))
    sl = tr.group_by("event_id").agg(pl.col("user_id").first(), pl.col("timestamp").first(),
                                     pl.col("itemID").filter(pl.col("clicked") == 1).first().alias("won"))
    sl = sl.filter(pl.col("won").is_not_null())
    kc = np.ones(kmax + 1)                     # add-one; index 1..kmax
    kc[0] = 0
    wins, avail = defaultdict(float), defaultdict(float)
    n = 0
    for u, t, won in zip(sl["user_id"].to_list(), sl["timestamp"].to_list(), sl["won"].to_list()):
        f = ctx.feats(u, t, t)
        if won not in f:
            continue
        n += 1
        order = sorted(f, key=lambda i: -f[i]["last"])
        kc[min(order.index(won) + 1, kmax)] += 1
        for i in f:
            avail[i] += 1
        wins[won] += 1
    fk = kc / kc.sum()
    g = sum(wins.values()) / max(sum(avail.values()), 1)
    q = {i: (wins[i] + strength * g) / (avail[i] + strength) for i in avail}
    return {"f": fk, "q": q, "q_prior": g, "n": n, "kmax": kmax}


def recency_rank(f):
    """item -> 1-based rank of its last click among the user's valid past clicks (1 = most recent)."""
    return {i: r + 1 for r, i in enumerate(sorted(f, key=lambda i: -f[i]["last"]))}


def load_policies():
    pols = []
    for p in sorted(glob.glob(os.path.join(HERE, "policy_*.py"))):
        spec = importlib.util.spec_from_file_location(os.path.basename(p)[:-3], p)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        pols.append(mod)
    return pols


def main():
    d, cat_p = sys.argv[1], sys.argv[2]
    fb = pl.read_parquet(f"{d}/feedback_long.parquet").with_columns(pl.col("timestamp").cast(pl.Int64),
                                                                       pl.col("clicked").cast(pl.Int8))
    ctx = Ctx(fb, pl.read_parquet(cat_p))
    ctx.beta_mom, ctx.CUT, ctx.DAY = beta_mom, CUT, DAY
    ctx.repeat_quality, ctx.recency_rank = repeat_quality, recency_rank
    pols = load_policies()
    for p in pols:
        if hasattr(p, "prepare"):
            p.prepare(ctx)

    win = fb.filter((pl.col("timestamp") >= CUT) & (pl.col("timestamp") < CUT + 2 * DAY))
    sl = win.group_by("event_id").agg(pl.col("itemID"), pl.col("user_id").first(), pl.col("timestamp").first(),
                                      pl.col("itemID").filter(pl.col("clicked") == 1).first().alias("won"))
    sl = sl.filter(pl.col("won").is_not_null()).sort("timestamp")
    rng = np.random.default_rng(0)
    names = ["TD", "M2 random tie"] + [p.NAME for p in pols]
    rows = []                                   # (day, user, {policy: hit}, {policy: pick}, slate items)
    for items, u, t, won in zip(sl["itemID"].to_list(), sl["user_id"].to_list(), sl["timestamp"].to_list(),
                                sl["won"].to_list()):
        f = ctx.feats(u, CUT, t)
        if not f:
            continue
        pk = {"M2": max(f, key=lambda i: (f[i]["cnt"], f[i]["last"])),
              "TD": max(f, key=lambda i: (f[i]["cnt"], f[i]["dec"], f[i]["last"]))}
        top = max(v["cnt"] for v in f.values())
        c = sorted(i for i in f if f[i]["cnt"] == top)
        pk["M2 random tie"] = c[rng.integers(len(c))]
        for p in pols:
            pk[p.NAME] = p.pick(u, t, f, ctx) if hasattr(p, "pick") else max(f, key=lambda i: p.key(i, f[i], ctx))
        rows.append((int((t - CUT) // DAY), u, {k: v == won for k, v in pk.items()}, pk, set(items)))
    for p in pols:
        if hasattr(p, "report"):
            p.report(ctx, rows)
    print(f"rows with a valid past click: {len(rows):,}; M2 hit 12 Jan "
          f"{np.mean([r[2]['M2'] for r in rows if r[0] == 0]):.4f}, 13 Jan "
          f"{np.mean([r[2]['M2'] for r in rows if r[0] == 1]):.4f} (anchor 0.5113 / 0.5223)")

    us = np.array([r[1] for r in rows])
    uu, inv = np.unique(us, return_inverse=True)
    W = [np.bincount(np.random.default_rng(50 + b).integers(0, len(uu), len(uu)), minlength=len(uu))[inv]
         for b in range(1000)]

    def delta(a, b, sel):
        m = np.array([sel(r) for r in rows])
        dl = np.array([float(r[2][a]) - float(r[2][b]) for r in rows])
        est = dl[m].mean()
        se = np.std([(w[m] * dl[m]).sum() / w[m].sum() for w in W])
        return est, se

    summary = []
    for k in names:
        print(f"\n{k}:")
        res = {}
        for base in ("M2", "TD"):
            if k == base:
                continue
            for name, sel in (("12 Jan", lambda r: r[0] == 0), ("13 Jan", lambda r: r[0] == 1), ("pooled", lambda r: True)):
                e, s = delta(k, base, sel)
                res[(base, name)] = (e, s)
                print(f"  {name:<7} d vs {base} {e:+.4f} +- {s:.4f} (z {e / s if s else 0:+.1f})")
        D = [r for r in rows if r[3][k] != r[3]["M2"]]
        both = [r for r in D if r[3][k] in r[4] and r[3]["M2"] in r[4]]
        print(f"  picks differ from M2 {len(D) / len(rows):.3f}; on slate where they differ: "
              f"M2 {np.mean([r[3]['M2'] in r[4] for r in D]) if D else float('nan'):.3f}, "
              f"{k} {np.mean([r[3][k] in r[4] for r in D]) if D else float('nan'):.3f}"
              + (f"; head-to-head both on slate (n={len(both):,}): M2 {np.mean([r[2]['M2'] for r in both]):.3f}, "
                 f"{k} {np.mean([r[2][k] for r in both]):.3f}" if both else ""))
        if k not in ("TD", "M2 random tie"):
            e, s = res[("M2", "pooled")]
            ok = e > 2 * s and res[("M2", "12 Jan")][0] > 0 and res[("M2", "13 Jan")][0] > 0
            et, st = res[("TD", "pooled")]
            summary.append((e, k, s, ok, et, st, et > 2 * st))
    print("\nRANKING (pooled d vs M2; PREREG rules):")
    for e, k, s, ok, et, st, over in sorted(summary, reverse=True):
        print(f"  {k:<22} {e:+.4f} +- {s:.4f} (z {e / s:+.1f})  {'PASS' if ok else 'FAIL'} vs M2 | "
              f"vs TD {et:+.4f} +- {st:.4f} (z {et / st if st else 0:+.1f}) {'-> propose over TD' if ok and over else ''}")

    # PREREG2: fair head-to-head = rows where BOTH picks are on the historical slate (equal picks count 0)
    def fair(a, b):
        m = np.array([(r[3][a] in r[4]) and (r[3][b] in r[4]) for r in rows])
        dl = np.array([float(r[2][a]) - float(r[2][b]) for r in rows])
        if not m.any():
            return float("nan"), float("nan"), 0, 0
        est = dl[m].mean()
        se = np.std([(w[m] * dl[m]).sum() / max(w[m].sum(), 1) for w in W])
        differ = int(sum(1 for r, mm in zip(rows, m) if mm and r[3][a] != r[3][b]))
        return est, se, int(m.sum()), differ

    print("\nFAIR HEAD-TO-HEAD (PREREG2: both picks on slate; decides with the team metric vs TD >= -1 SE):")
    fair_rows = []
    for e, k, s, ok, et, st, over in summary:
        fe, fs, n_both, n_diff = fair(k, "TD")
        fm, fms, _, _ = fair(k, "M2")
        promising = fe > 2 * fs and et >= -st
        strong = promising and et > 2 * st
        fair_rows.append((fe, k, fs, n_both, n_diff, fm, fms, et, st, promising, strong))
    for fe, k, fs, n_both, n_diff, fm, fms, et, st, promising, strong in sorted(fair_rows, reverse=True):
        print(f"  {k:<22} fair vs TD {fe:+.4f} +- {fs:.4f} (z {fe / fs if fs else 0:+.1f}; rows {n_both:,}, picks differ "
              f"{n_diff:,}) | fair vs M2 {fm:+.4f} +- {fms:.4f} | team metric vs TD {et:+.4f} +- {st:.4f} -> "
              f"{'STRONG' if strong else ('PROMISING' if promising else 'no')}")


if __name__ == "__main__":
    main()
