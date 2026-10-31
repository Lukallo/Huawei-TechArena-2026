#!/usr/bin/env python3
"""Q32 + Q33 gate: columns from r6b_q32_feats.py as residuals over the tsfx24g exposure bag (r6b_gate.py frame).
  ARMS=h10,q33 python r6b_q32_gate.py
"""
import os

import numpy as np

from r6b_gate import gate

if __name__ == "__main__":
    F = dict(np.load("data/r6b_q32_va.npz"))
    pick = lambda *pre: {k: v for k, v in F.items() if k.startswith(pre)}
    arms = {"h3": pick("q32_h3_"), "h10": pick("q32_h10_"), "h30": pick("q32_h30_"),
            "clk": pick("q32_c0.1_", "q32_c0.3_"), "grp5": pick("q32_grp5"), "q33": pick("q33_"),
            "q32_all": pick("q32_"), "all": pick("q32_", "q33_")}
    sel = os.environ.get("ARMS")
    if sel:
        arms = {a: v for a, v in arms.items() if a in sel.split(",")}
    gate(arms, "q32")
