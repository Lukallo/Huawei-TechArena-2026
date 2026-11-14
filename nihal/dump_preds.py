#!/usr/bin/env python3
"""Run a solution folder's predict() on a data directory and save what it yields as rowid,itemID (for review_round.py).

  python nihal/dump_preds.py MODEL_DIR DATA_DIR preds.csv [--batch-size 256]

MODEL_DIR is the unzipped submission folder (the one holding solution.py). Prints wall time and row count.
Use the same environment as scoring (source /opt/techarena/bin/activate-torch).
"""
import argparse
import csv
import os
import sys
import time


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("model_dir")
    ap.add_argument("data_dir")
    ap.add_argument("out")
    ap.add_argument("--batch-size", type=int, default=256)
    a = ap.parse_args(argv)
    model_dir = os.path.abspath(a.model_dir)
    data_dir = os.path.abspath(a.data_dir)
    out = os.path.abspath(a.out)
    os.chdir(model_dir)                    # as at scoring: the zip folder is the cwd and on sys.path
    sys.path.insert(0, model_dir)
    t0 = time.time()
    import solution                        # noqa: E402
    n = 0
    with open(out, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["rowid", "itemID"])
        for batch in solution.predict(data_dir, a.batch_size):
            w.writerows(batch)
            n += len(batch)
    print(f"{n} rows in {time.time() - t0:.1f} s -> {out}")


if __name__ == "__main__":
    main()
