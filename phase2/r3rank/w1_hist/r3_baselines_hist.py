#!/usr/bin/env python3
"""COPY of Tanmai's tanmai/r3-baselines @ 5af10722 r3_baselines.py (via shaurya/r3-rank w1_s2).
Changes (Shaurya, #72 checklist): --split S1|S2 picks the split; every table is also printed per history group
(the user's click count in the fit window: 0, 1-5, 6-20, 20+). Scoring, features and lane A are unchanged.
#72 round 3 (W1): simple baselines on a time split inside the round-3 feedback.

  python -I r3_baselines.py ROUND3_INPUT_DIR

Fit = days 0-1 (6-7 Jan), test = day-2 (8 Jan) slates with exactly one click and >= 2 items (Adarsh's W5 split).
Features use only fit-period events: item clicks / impressions, the user's past clicks and past skips (shown, not
clicked). Metrics: slate_acc (top score is the clicked item, random tie-break) and within-slate AUC, user bootstrap SE,
paired vs smoothed CTR. Lane A and decayed CTR are not in this first pass.
"""
import glob
import sys

import numpy as np
import polars as pl

sys.stdout.reconfigure(encoding="utf-8")
DAY = 86400
T0 = 1736121600                     # 6 Jan 00:00 UTC
PRIOR = 20.0


def main():
    d = sys.argv[1]
    # four standalone parquet parts (row-split; each matches SHA256SUMS.txt)
    fb = pl.concat([pl.read_parquet(p) for p in sorted(glob.glob(f"{d}/feedback_long.part*of4.parquet"))])
    fb = fb.rename({"itemID": "item"}).with_columns(pl.col("timestamp").cast(pl.Int64),
                                                    pl.col("clicked").cast(pl.Int8),
                                                    ((pl.col("timestamp") - T0) // DAY).alias("day"))
    if "--users" in sys.argv:              # memory: S1 lane A OOMs at 13.5 GB in a 15 GB sandbox -> user subsample
        frac = float(sys.argv[sys.argv.index("--users") + 1])
        fb = fb.filter((pl.col("user_id").hash(seed=7) % 1000) < int(frac * 1000))
        print(f"user subsample {frac:.2f} (hash seed 7): {fb['user_id'].n_unique():,} users")
    split = sys.argv[sys.argv.index("--split") + 1] if "--split" in sys.argv else "S1"
    cut = {"S1": 2, "S2": 1}[split]          # S1: fit d0-1 -> test d2 (Tanmai); S2: fit d0 -> test d1
    fit, te = fb.filter(pl.col("day") < cut), fb.filter(pl.col("day") == cut)
    print(f"split {split}: fit days < {cut}, test day {cut}")
    print(f"rows {fb.height:,}; fit rows {fit.height:,}; test rows {te.height:,}; click rate per row "
          f"{fb['clicked'].mean():.4f}")
    fit = fit.select("event_id", "user_id", "item", "timestamp", "clicked")   # memory: lane A OOM'd at 15 GB
    del fb

    it = fit.group_by("item").agg(pl.col("clicked").sum().alias("clk"), pl.len().alias("imp"))
    g = it["clk"].sum() / it["imp"].sum()
    it = it.with_columns(((pl.col("clk") + PRIOR * g) / (pl.col("imp") + PRIOR)).alias("ctr"))
    # #89 decayed CTR: w = exp(-(t_end - t) / 48 h), same prior 20 * g (phase2/dctr/PREREG.md)
    t_end = int(fit["timestamp"].max()) + 1
    dw = fit.with_columns((-(t_end - pl.col("timestamp")) / (48.0 * 3600)).exp().alias("w"))
    dc = dw.group_by("item").agg((pl.col("w") * pl.col("clicked")).sum().alias("wc"), pl.col("w").sum().alias("wi"))
    it = it.join(dc.with_columns(((pl.col("wc") + PRIOR * g) / (pl.col("wi") + PRIOR)).alias("dctr"))
                 .select("item", "dctr"), on="item", how="left")
    pc = fit.filter(pl.col("clicked") == 1).select("user_id", "item").unique().with_columns(pl.lit(1).alias("pastclick"))
    sk = (fit.group_by("user_id", "item").agg(pl.col("clicked").max().alias("c"))
          .filter(pl.col("c") == 0).select("user_id", "item").with_columns(pl.lit(1).alias("skipped")))

    ev = te.group_by("event_id").agg(pl.col("clicked").sum().alias("nc"), pl.len().alias("n"))
    keep = ev.filter((pl.col("nc") == 1) & (pl.col("n") >= 2)).select("event_id")
    t = (te.join(keep, on="event_id").join(it.select("item", "clk", "ctr", "dctr"), on="item", how="left")
         .join(pc, on=["user_id", "item"], how="left").join(sk, on=["user_id", "item"], how="left")
         .with_columns(pl.col("clk").fill_null(0), pl.col("ctr").fill_null(g), pl.col("dctr").fill_null(g),
                       pl.col("pastclick").fill_null(0), pl.col("skipped").fill_null(0)))
    rng = np.random.default_rng(0)
    t = t.with_columns(pl.Series("u", rng.random(t.height)))
    print(f"test slates (one click, >=2 items): {keep.height:,}; users {t['user_id'].n_unique():,}; "
          f"slates with a past-clicked item {t.group_by('event_id').agg(pl.col('pastclick').max())['pastclick'].mean():.3f}; "
          f"clicked item was a past click {t.filter(pl.col('clicked') == 1)['pastclick'].mean():.3f}")

    scores = {
        "uniform": pl.lit(0.0),
        "popularity": pl.col("clk").cast(pl.Float64),
        "ctr": pl.col("ctr"),
        "decayed ctr (#89, 48 h)": pl.col("dctr"),
        "past-click flag": pl.col("pastclick") + 1e-6 * pl.col("ctr"),
        "ctr x fatigue": pl.col("ctr") * pl.when(pl.col("skipped") == 1).then(0.35).otherwise(1.0),
        "past-click, else ctr x fatigue": pl.col("pastclick") * 10
        + pl.col("ctr") * pl.when(pl.col("skipped") == 1).then(0.35).otherwise(1.0),
    }
    if "--laneA" in sys.argv:
        t = t.with_columns(pl.Series("laneA", lane_a_scores(fit, t)))
        scores["lane A (venue_offer.fit_model)"] = pl.col("laneA")
    res = {}
    for name, s in scores.items():
        x = t.with_columns((s + 1e-9 * pl.col("u")).alias("s"))
        per = x.group_by("event_id").agg(
            pl.col("user_id").first(),
            (pl.col("s").arg_max() == pl.col("clicked").arg_max()).cast(pl.Float64).alias("acc"),
            ((pl.col("s").filter(pl.col("clicked") == 0) < pl.col("s").filter(pl.col("clicked") == 1).first())
             .mean()).alias("auc")).sort("event_id")
        res[name] = per
    nclk = fit.filter(pl.col("clicked") == 1).group_by("user_id").agg(pl.len().alias("h"))
    hu = res["ctr"].select("user_id").join(nclk, on="user_id", how="left")["h"].fill_null(0).to_numpy()
    grp = np.select([hu == 0, hu <= 5, hu <= 20], ["0", "1-5", "6-20"], "20+")
    users = res["ctr"]["user_id"].to_numpy()
    for gname in ["all", "0", "1-5", "6-20", "20+"]:
        mask = np.ones(len(users), bool) if gname == "all" else grp == gname
        if mask.sum() == 0:
            print(f"\n### history {gname}: no slates"); continue
        uu, inv = np.unique(users[mask], return_inverse=True)
        W = [np.bincount(np.random.default_rng(10 + b).integers(0, len(uu), len(uu)), minlength=len(uu))[inv]
             for b in range(200)]
        se = lambda v: np.std([(w * v).sum() / w.sum() for w in W])  # noqa: E731
        base_acc, base_auc = res["ctr"]["acc"].to_numpy()[mask], res["ctr"]["auc"].to_numpy()[mask]
        print(f"\n### history {gname} clicks in fit window: {mask.sum():,} slates, {len(uu):,} users")
        print("| scorer | slate_acc | within-slate AUC | d acc vs ctr | d AUC vs ctr |\n|---|---|---|---|---|")
        for name, per in res.items():
            a, u = per["acc"].to_numpy()[mask], per["auc"].to_numpy()[mask]
            da, du = a - base_acc, u - base_auc
            print(f"| {name} | {a.mean():.4f} ± {se(a):.4f} | {u.mean():.4f} ± {se(u):.4f} | "
                  f"{da.mean():+.4f} ± {se(da):.4f} | {du.mean():+.4f} ± {se(du):.4f} |")

def lane_a_scores(fit, t):
    """Lane A as the submission trains it (venue_offer.fit_model) on the fit period; p(click) for each test row.
    Test histories = the user's last 20 fit-period clicks (oldest first), as at x_pred time."""
    import os
    import time
    root = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", ".."))
    sys.path[:0] = [os.path.join(root, "venue", "agents"), os.path.join(root, "phase2", "offer"), root]
    import venue_offer                                         # noqa: E402
    t0 = time.time()
    items = pl.concat([fit["item"], t["item"]]).unique().to_list()
    users = pl.concat([fit["user_id"], t["user_id"]]).unique().to_list()
    imap, umap = {s: i for i, s in enumerate(items)}, {s: i for i, s in enumerate(users)}
    hist = fit.select(pl.col("event_id"), pl.col("user_id").replace_strict(umap).alias("user_id"),
                      pl.col("item").replace_strict(imap).alias("item_id"), "timestamp", "clicked")
    m = venue_offer.fit_model(hist, [], len(items))
    print(f"lane A fitted in {time.time() - t0:.0f}s", flush=True)
    c = hist.filter(pl.col("clicked") == 1).sort("timestamp")
    hs = {}
    for u, i, ts in zip(c["user_id"].to_list(), c["item_id"].to_list(), c["timestamp"].to_list()):
        hs.setdefault(u, []).append((i, ts, 1))
    tt = t.with_columns(pl.col("user_id").replace_strict(umap).alias("u_d"),
                        pl.col("item").replace_strict(imap).alias("i_d"))
    ev = tt.group_by("event_id", maintain_order=True).agg(pl.col("u_d").first(), pl.col("i_d"))
    S = max(len(x) for x in ev["i_d"].to_list())
    cand = np.full((ev.height, S), -1, np.int64)
    for r, its in enumerate(ev["i_d"].to_list()):
        cand[r, :len(its)] = its
    sc = m.score([hs.get(u, [])[-20:] for u in ev["u_d"].to_list()], cand)
    look = {(e, int(i)): float(s) for e, row_i, row_s in zip(ev["event_id"].to_list(), cand, sc)
            for i, s in zip(row_i, row_s) if i >= 0}
    out = [look[(e, i)] for e, i in zip(tt["event_id"].to_list(), tt["i_d"].to_list())]
    print(f"lane A scored in {time.time() - t0:.0f}s", flush=True)
    return out


if __name__ == "__main__":
    main()
