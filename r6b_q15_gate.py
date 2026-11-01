#!/usr/bin/env python3
"""Q15 gate: global-basis exposure columns (r6b_q15_feats.py) as residuals over the tsfx24g bag (r6b_gate frame).
Arms: gf (the 38 rebuilt Q11 columns added), gfB (gf + the click-augmented cos), gfcos (gf_ex_cos + dmax only).
"""
import numpy as np

from r6b_gate import gate

if __name__ == "__main__":
    F = dict(np.load("data/r6b_q15_va.npz"))
    gf = {k: v for k, v in F.items() if k.startswith("gf_")}
    arms = {"gfcos": {k: F[k] for k in ("gf_ex_cos", "gf_ex_cos_dmax")}, "gf": gf,
            "gfB": {**gf, "gfB_cos": F["gfB_cos"], "gfB_cos_dmax": F["gfB_cos_dmax"]}}
    gate(arms, "q15")
