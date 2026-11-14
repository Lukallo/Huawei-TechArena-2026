"""#94: replay one submitted solution on a round's x_pred under several k_model values (one fresh process each).

usage: python phase2/kmodel/run_k.py MODEL_DIR DATA_DIR OUT_DIR [--k 10,20,50] [--alpha A] [--batch-size 256]
  MODEL_DIR  the UNZIPPED submitted model_rN.zip (the folder holding solution.py)
  writes OUT_DIR/preds_k{K}.csv (rowid,itemID) and prints rows + wall time per k; use the scoring venv.
  --alpha sets SOLUTION_APPEAL_ALPHA for every run (only if #86 ships an appeal blend; otherwise leave it out).
Laptop only: a person copies the zip and the round files off the VM first (agents never touch the VM).
"""
import argparse
import csv
import os
import subprocess
import sys
import time


def one(model_dir, data_dir, out, batch_size):
    os.chdir(model_dir)                       # as at scoring: the zip folder is the cwd and on sys.path
    sys.path.insert(0, model_dir)
    import solution  # noqa: E402
    n = 0
    with open(out, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["rowid", "itemID"])
        for batch in solution.predict(data_dir, batch_size):
            w.writerows(batch)
            n += len(batch)
    return n


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("model_dir")
    ap.add_argument("data_dir")
    ap.add_argument("out_dir")
    ap.add_argument("--k", default="10,20,50")
    ap.add_argument("--alpha")
    ap.add_argument("--batch-size", type=int, default=256)
    ap.add_argument("--one", help=argparse.SUPPRESS)          # child mode: write this one preds file
    a = ap.parse_args(argv)
    md, dd, od = (os.path.abspath(p) for p in (a.model_dir, a.data_dir, a.out_dir))
    if a.one:
        t = time.time()
        n = one(md, dd, a.one, a.batch_size)
        print(f"{n} rows in {time.time() - t:.1f} s")
        return
    if a.alpha is not None and float(a.alpha) != 0.0:     # #113: refuse a silent no-op
        src = open(os.path.join(md, "solution.py")).read()
        miss = [w for w, ok in (('"appeal_alpha" in solution.py SETTINGS', '"appeal_alpha"' in src),
                                ("item_ctr.json in MODEL_DIR", os.path.exists(os.path.join(md, "item_ctr.json"))))
                if not ok]
        if miss:
            raise SystemExit(f"--alpha {a.alpha} cannot take effect: missing {', '.join(miss)}. Patch the folder: copy "
                             "main's venue/solution/solution.py and an item_ctr.json from venue/solution/prepare.py "
                             "(phase2/appeal/DECIDE_R2.md, #113).")
    os.makedirs(od, exist_ok=True)
    for k in [int(v) for v in a.k.split(",")]:
        env = dict(os.environ, SOLUTION_K_MODEL=str(k))
        if a.alpha is not None:
            env["SOLUTION_APPEAL_ALPHA"] = str(a.alpha)
        out = os.path.join(od, f"preds_k{k}.csv")
        r = subprocess.run([sys.executable, os.path.abspath(__file__), md, dd, od, "--one", out,
                            "--batch-size", str(a.batch_size)], env=env, capture_output=True, text=True)
        last = (r.stdout.strip().splitlines() or ["(no output)"])[-1]
        print(f"k_model {k}: {last}" + ("" if r.returncode == 0 else f"  FAILED rc {r.returncode}: {r.stderr[-400:]}"))


if __name__ == "__main__":
    main()
