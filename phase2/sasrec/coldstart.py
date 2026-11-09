#!/usr/bin/env python3
"""Cold-start timing: torch path (sasrec.load + score) vs numpy path (sasrec_np.load + score), each in a fresh process.

    python phase2/sasrec/coldstart.py --pt MODEL.pt [--users 10000] [--k 50] [--reps 3]

Writes MODEL.npz (export_numpy) next to MODEL.pt, random typed histories (20 clicks + 20 skips per user), then runs
each path `reps` times in a new interpreter and reports wall time (median), plus `python -X importtime` totals.
"""
import argparse
import os
import re
import subprocess
import sys
import tempfile
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))

CHILD = r'''
import sys, time, numpy as np
t0 = time.perf_counter()
sys.path.insert(0, {here!r})
z = np.load({data!r})
it, ts, rs, cand = z["it"], z["ts"], z["rs"], z["cand"]
hs = [list(zip(a.tolist(), b.tolist(), c.tolist())) for a, b, c in zip(it, ts, rs)]
if {mode!r} == "torch":
    import torch; torch.set_num_threads({threads})
    import sasrec as S
    m = S.load({pt!r}, dev=torch.device("cpu"))
else:
    import sasrec_np as S
    m = S.load({npz!r})
t1 = time.perf_counter()
p = S.score(m, hs, cand)
t2 = time.perf_counter()
print(f"RESULT load {{t1 - t0:.3f}} score {{t2 - t1:.3f}} total {{t2 - t0:.3f}} checksum {{float(np.nansum(np.where(np.isfinite(p), p, 0))):.4f}}")
'''


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pt", required=True)
    ap.add_argument("--users", type=int, default=10000)
    ap.add_argument("--k", type=int, default=50)
    ap.add_argument("--reps", type=int, default=3)
    ap.add_argument("--threads", type=int, default=2)
    a = ap.parse_args()
    sys.path.insert(0, HERE)
    import torch
    torch.set_num_threads(a.threads)
    import sasrec as S
    m = S.load(a.pt, dev=torch.device("cpu"))
    npz = os.path.splitext(a.pt)[0] + ".npz"
    S.export_numpy(m, npz)
    rng = np.random.default_rng(0)
    n, L = a.users, 40
    it = rng.integers(0, m.n_items, (n, L)); ts = np.sort(rng.integers(1_700_000_000, 1_700_600_000, (n, L)), 1)
    rs = np.tile(np.r_[np.ones(20, int), np.zeros(20, int)], (n, 1))
    cand = rng.integers(0, m.n_items, (n, a.k))
    with tempfile.TemporaryDirectory() as td:
        data = os.path.join(td, "h.npz")
        np.savez(data, it=it, ts=ts, rs=rs, cand=cand)
        out = {}
        for mode in ("torch", "numpy"):
            code = CHILD.format(here=HERE, data=data, mode=mode, pt=a.pt, npz=npz, threads=a.threads)
            walls, lines = [], []
            for _ in range(a.reps):
                t = time.perf_counter()
                r = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True,
                                   env=dict(os.environ, OMP_NUM_THREADS=str(a.threads)))
                walls.append(time.perf_counter() - t)
                lines.append([x for x in r.stdout.splitlines() if x.startswith("RESULT")] or [r.stderr[-500:]])
            imp = subprocess.run([sys.executable, "-X", "importtime", "-c",
                                  f"import sys; sys.path.insert(0, {HERE!r}); import " + ("torch, sasrec" if mode == "torch" else "sasrec_np")],
                                 capture_output=True, text=True)
            cum = [int(x.group(1)) for x in re.finditer(r"import time:\s+\d+ \|\s+(\d+) \|\s*\S", imp.stderr)
                   if not x.group(0).endswith(" ")]
            top = max(cum) / 1e6 if cum else float("nan")
            out[mode] = (float(np.median(walls)), top, lines[-1][0])
            print(f"{mode:6s} fresh-process wall (median of {a.reps}) {np.median(walls):.2f}s; -X importtime top-level "
                  f"cumulative {top:.2f}s; {lines[-1][0]}", flush=True)
        print(f"users {n}, k {a.k}, history 40 typed events, threads {a.threads}, npz {os.path.getsize(npz) / 1e6:.2f} MB")


if __name__ == "__main__":
    main()
