#!/usr/bin/env python3
"""box1 R90: our TASTE-FREE pipeline cols (counts / ctr / recency / history structure / transitions) for every Russ-YANG rg4 frame,
computed by pipeline.build(c, D, frame events) at the frame's OWN cutoff c (same code as every K24 cache), keyed by rowid; merged with
rgxg6_ into rgxg6c_ (the --extra of r7_rg_lgbx.py). Taste cols (svd/sph/ft/post/mf/oe/kappa/u_noclick_util/u_exp_clicks/i_svd) dropped.
  DATA_DIR=box/work/k24 <BASE flags> python box/r90_frames.py <cutoff>
"""
import os, re, sys, time
import numpy as np, polars as pl
c = int(sys.argv[1]); F = "/home/dcvetkovic/work/nesto/jobs/adarsh-r7-1/data/rg/repo/data/feat"
TRAIN_CSV = "/home/dcvetkovic/work/nesto/jobs/adarsh-r7-1/data/rg/repo/train.csv"
frames = [(t, e) for e in (1737676800, 1737936000) for t in ("day", "first") if c < e and os.path.exists(f"{F}/rg4_{c}_{t}_{e}.parquet")]
frames += [(t, 0) for t in ("val", "eval") if os.path.exists(f"{F}/rg4_{c}_{t}_0.parquet")]
todo = [(t, e) for t, e in frames if not os.path.exists(f"{F}/rgxg6c_{c}_{t}_{e}.parquet") and os.path.exists(f"{F}/rgxg6_{c}_{t}_{e}.parquet")]
if not todo:
    print(f"cutoff {c}: nothing to do"); sys.exit(0)
sys.argv = [sys.argv[0]]
import pipeline as P
RX = re.compile(r"^(svd_|sph|ft_|post|mf_|u_oe|kappa|u_noclick_util|u_exp_clicks|i_svd_norm|pool_cos|cooc)")
rid_tr = pl.scan_csv(TRAIN_CSV, schema_overrides={"rowid": pl.String}).select("rowid").collect(engine="streaming")["rowid"]
pos_tr = pl.DataFrame({"rowid": rid_tr, "r": np.arange(len(rid_tr))})
pos_ev = pl.DataFrame({"rowid": P.E["r_rowid"].astype(str), "r": np.arange(len(P.E["r_rowid"]))})
for t, e in todo:
    t0 = time.time(); D = P.E if t == "eval" else P.T
    fr = pl.read_parquet(f"{F}/rg4_{c}_{t}_{e}.parquet", columns=["rowid"]).join(pos_ev if t == "eval" else pos_tr, on="rowid", how="left")
    assert fr["r"].null_count() == 0; R = fr["r"].to_numpy().astype(np.int64)
    assert (D["e_ts"][D["r_ev"][R]] >= c).all(), "scored rows before the cutoff"
    evs = np.unique(D["r_ev"][R]); X, _, rows, cols = P.build(c, D, evs, False)
    keep = [j for j, nm in enumerate(cols) if not RX.search(nm)]
    pos = np.full(len(D["r_ev"]), -1, np.int64); pos[rows] = np.arange(len(rows)); pr = pos[R]; assert (pr >= 0).all()
    df = pl.DataFrame({"rowid": fr["rowid"], **{f"pc_{cols[j]}": X[pr, j] for j in keep}})
    x = pl.read_parquet(f"{F}/rgxg6_{c}_{t}_{e}.parquet"); n0 = len(x)
    m = x.join(df, on="rowid", how="left"); assert len(m) == n0 and m[df.columns[1]].null_count() == 0
    m.write_parquet(f"{F}/rgxg6c_{c}_{t}_{e}.parquet")
    print(f"cutoff {c} {t}_{e}: {n0:,} rows, {len(keep)} taste-free pipeline cols -> rgxg6c ({time.time() - t0:.0f}s)", flush=True)
