"""#94: replay one submitted solution on a round's x_pred under several k_model values (one fresh process each).

usage: python phase2/kmodel/run_k.py MODEL_DIR DATA_DIR OUT_DIR [--k 10,20,50] [--alpha A] [--batch-size 256]
  MODEL_DIR  the UNZIPPED submitted model_rN.zip (the folder holding solution.py)
  writes OUT_DIR/preds_k{K}.csv (rowid,itemID) and prints rows + wall time per k; use the scoring venv.
  --alpha sets SOLUTION_APPEAL_ALPHA for every run (only if #86 ships an appeal blend; otherwise leave it out).
  Hard error (exit 3, #113) if an override can't take effect: the zip's solution.py lacks the SETTINGS key (the round-1
  venue-v2.1 zip has no appeal_alpha), or alpha > 0 without item_ctr.json. Recipe for alpha 1 on round 1: PREREG.md.
Laptop only: a person copies the zip and the round files off the VM first (agents never touch the VM).
"""
import argparse
import csv
import os
import subprocess
import sys
import time


CANT = 3                                      # child exit code: a requested setting cannot take effect (#113)


def check_settings(solution, model_dir):
    """#113: solution.py only applies SOLUTION_<KEY> for keys already in its SETTINGS, so an override the zip doesn't
    know is silently ignored. Refuse instead of writing offers for the wrong policy."""
    bad = []
    keys = getattr(solution, "SETTINGS", {})
    for env, key in (("SOLUTION_K_MODEL", "k_model"), ("SOLUTION_APPEAL_ALPHA", "appeal_alpha")):
        if os.environ.get(env) is not None and key not in keys:
            bad.append(f"{env} is set but this solution.py has no '{key}' in SETTINGS (it would be ignored)")
    if float(os.environ.get("SOLUTION_APPEAL_ALPHA", "0") or 0) > 0 and "appeal_alpha" in keys:
        md = solution.model_dir() if hasattr(solution, "model_dir") else None
        if not (md and os.path.exists(os.path.join(md, "item_ctr.json"))):
            bad.append(f"SOLUTION_APPEAL_ALPHA > 0 but there is no item_ctr.json next to model_meta.json "
                       f"({md or 'model dir not found'}): solution.py would log 'appeal: off' and rank at alpha 0")
    return bad


def one(model_dir, data_dir, out, batch_size):
    os.chdir(model_dir)                       # as at scoring: the zip folder is the cwd and on sys.path
    sys.path.insert(0, model_dir)
    import solution  # noqa: E402
    bad = check_settings(solution, model_dir)
    if bad:
        print("CANNOT TAKE EFFECT: " + "; ".join(bad) + ". See phase2/kmodel/PREREG.md 'alpha 1 on the round-1 zip'.",
              file=sys.stderr)
        sys.exit(CANT)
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
    os.makedirs(od, exist_ok=True)
    for k in [int(v) for v in a.k.split(",")]:
        env = dict(os.environ, SOLUTION_K_MODEL=str(k))
        if a.alpha is not None:
            env["SOLUTION_APPEAL_ALPHA"] = str(a.alpha)
        out = os.path.join(od, f"preds_k{k}.csv")
        r = subprocess.run([sys.executable, os.path.abspath(__file__), md, dd, od, "--one", out,
                            "--batch-size", str(a.batch_size)], env=env, capture_output=True, text=True)
        if r.returncode == CANT:
            sys.exit(f"k_model {k}: {r.stderr.strip()[-600:]}\nNo offers written for this or later k values.")
        last = (r.stdout.strip().splitlines() or ["(no output)"])[-1]
        print(f"k_model {k}: {last}" + ("" if r.returncode == 0 else f"  FAILED rc {r.returncode}: {r.stderr[-400:]}"))


if __name__ == "__main__":
    main()
