#!/usr/bin/env python3
"""box2 R163 read-out: h6 vs d3 (same rg4 recipe, 4 seeds each), per period.
Seed preds (rowid, pred) -> mean of seed ranks -> mapped by train.csv rowid onto the pool val rows (va_rowidx order) / box5_d6_rows
(missing tie-break rows mean-filled). Reports each arm's bag AUC, h6 - d3, per-seed AUCs, and a 1000-event paired bootstrap of
the bag delta (P(h6 > d3), p10). Pre-registered (box2 05:0x): the lever is worth a full rgxg6 rebuild only if h6 > d3 on BOTH
periods with P >= 0.85."""
import glob, numpy as np, polars as pl
from sklearn.metrics import roc_auc_score as AUC
H = "/home/dcvetkovic/work/perftest/job_r163"; C = "/home/dcvetkovic/work/perftest/combo_in"
rid = pl.scan_csv(f"{H}/rg/train.csv", schema_overrides={"rowid": pl.String}).select("rowid").collect()["rowid"].to_numpy().astype(str)
P = np.load("/home/dcvetkovic/work/perftest/Huawei-TechArena-2026/adx/pool_rg/pool_r6_rg.npz")
SIDES = {"val": (rid[P["va_rowidx"]], P["y_va"].astype(int)),
         "d6": (rid[np.load(f"{C}/box5_d6_rows.npy")], np.load(f"{C}/box5_d6_y.npy").astype(int))}
for per, (keys, y) in SIDES.items():
    bag = {}
    for arm in ("d3", "h6"):
        fs = sorted(glob.glob(f"{H}/preds/{per}_{arm}_s*.parquet")); rks = []
        for f in fs:
            p = pl.DataFrame({"rowid": keys}).join(pl.read_parquet(f), on="rowid", how="left")["pred"].to_numpy().astype(float)
            p = np.nan_to_num(p, nan=np.nanmean(p)); rks.append(pl.Series(p).rank().to_numpy() / len(p))
        bag[arm] = np.mean(rks, 0) if rks else None
        print(f"{per} {arm}: {len(fs)} seeds, per-seed AUC {[round(AUC(y, r), 5) for r in rks]}, bag {AUC(y, bag[arm]):.5f}" if rks else f"{per} {arm}: no preds", flush=True)
    if bag["d3"] is None or bag["h6"] is None:
        continue
    d = AUC(y, bag["h6"]) - AUC(y, bag["d3"]); E = len(y) // 10; rb = np.random.default_rng(7); bs = []
    for _ in range(1000):
        e = rb.choice(E, E); i = (e[:, None] * 10 + np.arange(10)).ravel(); bs.append(AUC(y[i], bag["h6"][i]) - AUC(y[i], bag["d3"][i]))
    bs = np.array(bs)
    print(f"R163 {per}: h6 - d3 = {d:+.6f}; bootstrap P(h6 > d3) {(bs > 0).mean():.3f}, p10 {np.percentile(bs, 10):+.6f}; corr(h6, d3) {np.corrcoef(bag['h6'], bag['d3'])[0, 1]:.4f}", flush=True)
