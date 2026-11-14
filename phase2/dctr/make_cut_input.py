"""Copy a round input dir with feedback.jsonl cut to t < 8 Jan 00:00 UTC (the fit window of eval_dctr.py).
usage: python phase2/dctr/make_cut_input.py FULL_INPUT_DIR OUT_DIR   (OUT_DIR outside the repo: it holds data)"""
import json
import os
import shutil
import sys

CUT = 1736294400
src, dst = sys.argv[1:3]
os.makedirs(dst, exist_ok=True)
for f in ("catalog.csv", "x_pred.csv"):
    shutil.copy(os.path.join(src, f), os.path.join(dst, f))
n = k = 0
with open(os.path.join(src, "feedback.jsonl")) as fi, open(os.path.join(dst, "feedback.jsonl"), "w") as fo:
    for line in fi:
        n += 1
        if json.loads(line)["timestamp"] < CUT:
            fo.write(line); k += 1
print(f"kept {k:,} of {n:,} events (t < {CUT}) -> {dst}")
