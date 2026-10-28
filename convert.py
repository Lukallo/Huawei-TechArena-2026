#!/usr/bin/env python3
"""Stream train/evaluation CSV into compact integer numpy arrays (data/*.npz).

IDs are hashed to uint64 inside polars' streaming engine (so the 7 GB file is never
held in memory as text), then factorized to dense int32 indices with a vocabulary
shared between train and evaluation.

Rows:   r_ev, r_user, r_item, r_click (train) / r_rowid (eval)
Events: e_user, e_ts, e_tb, e_dt, history in CSR form (h_off, h_item, h_ts)

  python convert.py                                   # train.csv + evaluation.csv -> data/
  python convert.py --train T --evaluation E --out D  # e.g. the synthetic data from make_synth.py
"""
import argparse
import os
import sys
import time

import numpy as np
import polars as pl

def hashed(c):
    return pl.col(c).hash(seed=7)


def load(path, has_label):
    t = time.time()
    lf = pl.scan_csv(path, infer_schema=False)
    cols = [hashed("event_id").alias("ev"), hashed("user_id").alias("u"), hashed("item_id").alias("i")]
    if has_label:
        cols.append(pl.col("clicked").cast(pl.Int8).alias("y"))
    else:
        cols.append(pl.col("rowid"))
    rows = lf.select(cols).collect(engine="streaming")
    print(f"  {path}: rows {rows.height:,} ({time.time()-t:.0f}s)", file=sys.stderr, flush=True)

    ev = (lf.select(
            hashed("event_id").alias("ev"), hashed("user_id").alias("u"),
            pl.col("timestamp").cast(pl.Int64).alias("ts"),
            pl.col("time_bucket").cast(pl.Int8).alias("tb"),
            pl.col("day_type").cast(pl.Int8).alias("dt"),
            pl.col("history_item_ids"), pl.col("history_timestamps"))
          .unique("ev", keep="any")
          .select("ev", "u", "ts", "tb", "dt",
                  pl.col("history_item_ids").str.extract_all(r"itm_[0-9a-f]+")
                    .list.eval(pl.element().hash(seed=7)).alias("hi"),
                  pl.col("history_timestamps").str.extract_all(r"\d+")
                    .cast(pl.List(pl.Int64)).alias("ht"))
          .collect(engine="streaming"))
    print(f"  {path}: events {ev.height:,} ({time.time()-t:.0f}s)", file=sys.stderr, flush=True)
    return rows, ev


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train", default="train.csv")
    ap.add_argument("--evaluation", default="evaluation.csv")
    ap.add_argument("--out", default="data")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    data = {"eval": load(a.evaluation, False), "train": load(a.train, True)}

    # shared vocabularies
    uv = np.unique(np.concatenate([np.concatenate([r["u"].to_numpy(), e["u"].to_numpy()])
                                   for r, e in data.values()]))
    iv = np.unique(np.concatenate([np.concatenate([r["i"].to_numpy(), e["hi"].explode().drop_nulls().to_numpy()])
                                   for r, e in data.values()]))
    print(f"  {len(uv):,} users, {len(iv):,} items", file=sys.stderr)

    for name, (rows, ev) in data.items():
        # event index order = time order; ties (whole-minute timestamps) broken by the event-id hash, so every run
        # gives the same indices (sort does not keep the arbitrary order unique() left them in)
        ev = ev.sort(["ts", "ev"])
        evh = ev["ev"].to_numpy()
        order = np.argsort(evh)
        r_ev = order[np.searchsorted(evh[order], rows["ev"].to_numpy())].astype(np.int32)
        hl = ev["hi"].list.len().to_numpy()
        assert (hl == ev["ht"].list.len().to_numpy()).all()
        offs = np.zeros(ev.height + 1, np.int64)
        np.cumsum(hl, out=offs[1:])
        out = dict(
            r_ev=r_ev,
            r_user=np.searchsorted(uv, rows["u"].to_numpy()).astype(np.int32),
            r_item=np.searchsorted(iv, rows["i"].to_numpy()).astype(np.int32),
            e_user=np.searchsorted(uv, ev["u"].to_numpy()).astype(np.int32),
            e_ts=ev["ts"].to_numpy(), e_tb=ev["tb"].to_numpy(), e_dt=ev["dt"].to_numpy(),
            h_off=offs,
            h_item=np.searchsorted(iv, ev["hi"].explode().drop_nulls().to_numpy()).astype(np.int32),
            h_ts=ev["ht"].explode().drop_nulls().to_numpy(),
        )
        assert (out["e_user"][r_ev] == out["r_user"]).all()
        if "y" in rows.columns:
            out["r_click"] = rows["y"].to_numpy()
        else:
            out["r_rowid"] = rows["rowid"].to_numpy().astype("U")
        np.savez(os.path.join(a.out, name + ".npz"), **out)
        print(f"  saved {name}", file=sys.stderr)
    np.savez(os.path.join(a.out, "meta.npz"), n_users=len(uv), n_items=len(iv))


if __name__ == "__main__":
    main()
