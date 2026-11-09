#!/usr/bin/env python3
"""Train the baseline (stage 0 = smoothed item CTR, stage 1 = LightGBM on FEATURES) and write a self-contained
submission folder: model files + predict.py + features.py + anytime.py.

  python train_baseline.py --train ROUND/train.csv --out SUBDIR [--val-days 1] [--rounds 2000] [--student]

Validation: the last --val-days of train, each user's first event there (same selection as the test).
"""
import argparse
import json
import os
import pickle
import shutil
import sys
import time

import numpy as np
import polars as pl

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", ".."))
import features as F  # noqa: E402
from toolkit import gbdt  # noqa: E402
from toolkit.valid import AUC  # noqa: E402

DAY = 86400


def first_events(df):
    ev = df.sort("timestamp").group_by("user_id").agg(pl.col("event_id").first())
    return df.join(ev, on=["user_id", "event_id"], how="semi")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--val-days", type=int, default=1)
    ap.add_argument("--rounds", type=int, default=2000)
    ap.add_argument("--train-days", type=int, default=2, help="days of as-of training examples")
    ap.add_argument("--student", action="store_true", help="also fit a distilled stage-0 model (toolkit.distill)")
    a = ap.parse_args()
    t0 = time.time()
    log = lambda *m: print(f"[{time.time() - t0:5.0f}s]", *m, file=sys.stderr, flush=True)
    df = F.read(a.train).with_columns(pl.col("clicked").cast(pl.Int8))
    cut = (df["timestamp"].max() // DAY + 1 - a.val_days) * DAY
    fit_part, val_part = df.filter(pl.col("timestamp") < cut), first_events(df.filter(pl.col("timestamp") >= cut))
    log(f"train rows {fit_part.height:,}, val rows {val_part.height:,}")
    # as-of features: rows of day d get stats from days < d only (no row sees its own label), as at test time
    def asof(part, n_days):
        last = part["timestamp"].max() // DAY
        out = []
        for d in range(last - n_days + 1, last + 1):
            hist, rows = part.filter(pl.col("timestamp") < d * DAY), part.filter(pl.col("timestamp") // DAY == d)
            if hist.height and rows.height:
                out.append(F.build(rows, F.fit_stats(hist)))
        return pl.concat(out)

    Xf = asof(fit_part, a.train_days)
    Xv = F.build(val_part, F.fit_stats(fit_part))
    m = gbdt.fit(Xf.select(F.FEATURES).to_numpy(), Xf["clicked"].to_numpy(), Xv.select(F.FEATURES).to_numpy(),
                 Xv["clicked"].to_numpy(), device="cpu", rounds=a.rounds)
    pv = gbdt.predict(m, Xv.select(F.FEATURES).to_numpy())
    res = {"val_auc_gbdt": AUC(Xv["clicked"].to_numpy(), pv)(),
           "val_auc_stage0": AUC(Xv["clicked"].to_numpy(), Xv["item_ctr"].to_numpy())(), "best_iter": m[2],
           "train_rows": Xf.height, "val_rows": Xv.height}
    log("validation:", res)
    # final model: same scheme shifted to the end of train; test-time stats from ALL train rows
    Xa = asof(df, a.train_days)
    mf = gbdt.fit(Xa.select(F.FEATURES).to_numpy(), Xa["clicked"].to_numpy(), device="cpu",
                  params={"n": max(50, m[2])})
    st = F.fit_stats(df)
    os.makedirs(a.out, exist_ok=True)
    gbdt.save(mf, os.path.join(a.out, "gbdt"))
    with open(os.path.join(a.out, "stats.pkl"), "wb") as f:
        pickle.dump({"global_ctr": st["global_ctr"], "item": st["item"].to_dict(as_series=False),
                     "user": st["user"].to_dict(as_series=False)}, f)
    if a.student:
        from toolkit import distill
        S = distill.distill(Xv.select(F.FEATURES).to_numpy(), pv, top_k=8, feature_names=F.FEATURES)
        rep = distill.report(S, Xv.select(F.FEATURES).to_numpy(), Xv["clicked"].to_numpy(), pv)
        res["student_in_sample_val"] = {k: v for k, v in rep.items() if k != "keep"}
        S["booster"].save_model(os.path.join(a.out, "student.txt"))
        json.dump(S["names"], open(os.path.join(a.out, "student_features.json"), "w"))
    for f in ("predict.py", "features.py"):
        shutil.copy(os.path.join(HERE, f), a.out)
    shutil.copy(os.path.join(HERE, "..", "..", "toolkit", "anytime.py"), a.out)
    shutil.copy(os.path.join(HERE, "..", "..", "toolkit", "gbdt.py"), a.out)
    json.dump(res, open(os.path.join(a.out, "train_report.json"), "w"), indent=1)
    log(f"wrote {a.out}")


if __name__ == "__main__":
    main()
