#!/usr/bin/env python3
"""Q14 gate: SGNS item2vec columns (r6b_q14_sgns.py) as a residual over the tsfx24g exposure bag (r6b_gate).
  FILES=data/r6b_q14_va.npz,data/r6b_q14e30_va.npz python r6b_q14_gate.py
Arms: per file and per dim prefix (sg16, sg32), plus all columns of each file together.
"""
import os

import numpy as np

from r6b_gate import gate

if __name__ == "__main__":
    arms = {}
    for fn in os.environ.get("FILES", "data/r6b_q14_va.npz").split(","):
        F = dict(np.load(fn)); tag = os.path.basename(fn).replace("r6b_", "").replace("_va.npz", "")
        pre = sorted({k.split("_")[0] for k in F})
        for p in pre:
            arms[f"{tag}_{p}"] = {f"{tag}_{k}": v for k, v in F.items() if k.split("_")[0] == p}
        if len(pre) > 1:
            arms[f"{tag}_all"] = {f"{tag}_{k}": v for k, v in F.items()}
    gate(arms, os.environ.get("TAG", "q14"))
