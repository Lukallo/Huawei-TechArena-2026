#!/usr/bin/env python3
"""box1 copy of jobs/j8/r7_expo_frames.py with a d6 mode (score C6); run with cwd = jobs/j8. Round 7 R2: our Q11 exposure features (r5b_expo.exposure_feats) for every Russ-YANG rg4 frame, built per frame cutoff.
Leak rule as r6_expo_dump.py: base impressions = our train rows with event time strictly before the frame's cutoff
(labels never read), plus each target event's own slate. One SVD per frame file.
Writes data/rg/repo/data/feat/rgx_<cutoff>_<target>_<end>.parquet (rowid + o_<col> float32), the --extra input of
r7_rg_lgbx.py.
  python r7_expo_frames.py val|submit
"""
import os
import sys
import time

import numpy as np
import polars as pl

sys.path.insert(0, os.getcwd())
from r5b_expo import exposure_feats, first_event_mask

FEAT = "data/rg/repo/data/feat"
DAY = 86400
mode = sys.argv[1]
score = {"val": 1737676800, "d6": 1737849600, "c3": 1737590400, "submit": 1737936000}[mode]   # mia 10:03: unknown mode raises   # box1 R84d-d6: mode d6 = score cut C6 (score frame type "val")
NDAYS = int(os.environ.get("DAYS", 3))   # R170: DAYS=2 at origin C3 (no data before T0)
specs = [(score - k * DAY, t, score) for t in ("day", "first") for k in range(NDAYS, 0, -1)] + \
        [(score, "val" if mode in ("val", "d6", "c3") else "eval", 0)]
T = dict(np.load("data/train.npz")); r_ts = T["e_ts"][T["r_ev"]]
E = np.load("data/eval.npz")
rid = (pl.scan_csv("data/rg/repo/train.csv", schema_overrides={"rowid": pl.String}).select("rowid")
       .collect(engine="streaming")["rowid"])
pos_tr = pl.DataFrame({"rowid": rid, "r": np.arange(len(rid))})
pos_ev = pl.DataFrame({"rowid": E["r_rowid"].astype(str), "r": np.arange(len(E["r_rowid"]))})
for c, tgt, end in specs:
    outp = f"{FEAT}/rgx_{c}_{tgt}_{end}.parquet"
    if os.path.exists(outp):
        print(f"skip {outp}"); continue
    t0 = time.time()
    fr = pl.read_parquet(f"{FEAT}/rg4_{c}_{tgt}_{end}.parquet", columns=["rowid", "event"])
    ev_side = tgt == "eval"
    m = fr.join(pos_ev if ev_side else pos_tr, on="rowid", how="left")
    assert m["r"].null_count() == 0 and len(m) == len(fr)
    r = m["r"].to_numpy()
    if ev_side:
        u, it, ts, rev = E["r_user"][r], E["r_item"][r], E["e_ts"][E["r_ev"][r]], E["r_ev"][r]
    else:
        u, it, ts, rev = T["r_user"][r], T["r_item"][r], r_ts[r], T["r_ev"][r]
        assert (ts >= c).all(), "a target row lies before its frame cutoff"
    o = np.lexsort((r, rev)); rev_o = rev[o]                       # events of 10 consecutive rows, our row order
    assert len(o) % 10 == 0 and (rev_o.reshape(-1, 10) == rev_o.reshape(-1, 10)[:, :1]).all(), "events are not 10 rows"
    mb = r_ts < c
    F = exposure_feats(T["r_user"][mb], T["r_item"][mb], u[o], it[o], first_event_mask(u[o], ts[o]))
    inv = np.empty_like(o); inv[o] = np.arange(len(o))
    out = pl.DataFrame({"rowid": fr["rowid"], **{f"o_{k}": F[k][inv] for k in sorted(F)}})
    out.write_parquet(outp); del F, out
    print(f"{tgt} cutoff {time.strftime('%m-%d', time.gmtime(c))}: {len(fr):,} rows, base {mb.sum():,} ({time.time() - t0:.0f}s)",
          flush=True)
