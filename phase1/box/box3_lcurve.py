#!/usr/bin/env python3
"""box3 pre-test: learning curve of the production exposure family (box/family.py, unchanged) in TRAINING EVENTS.
Runs family.py's source with one extra ROWSEL value, sub<frac>: keep whole training events whose hashed event id falls in
the first <frac> of [0,1). Fixed val rows, same recipe (backbone init, exposure + Q23, bag configs, n* by val).
  ROWSEL=sub0.25 MODE=val DIR=box/work/k24 NAME=box3_lc025 SEEDS=1 python box/box3_lcurve.py
The slope of val AUC per doubling of training events says whether single-model strength is training-volume-limited.
"""
import os
import sys

src = open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "family.py")).read()
hook = 'elif ROWSEL:\n    raise SystemExit(f"unknown ROWSEL {ROWSEL}")'
assert hook in src
new = ('elif ROWSEL.startswith("sub"):\n'
       '    _ev = T["r_ev"][Rtr].astype(np.int64); _h = ((_ev * 2654435761) % 2**32) / 2**32\n'
       '    rows = np.flatnonzero(_h < float(ROWSEL[3:]))\n' + hook)
src = src.replace(hook, new)
sys.argv = [os.path.join(os.path.dirname(os.path.abspath(__file__)), "family.py")]
exec(compile(src, "family.py+sub", "exec"), {"__name__": "__main__", "__file__": sys.argv[0]})
