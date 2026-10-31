#!/usr/bin/env python3
"""Q9 gate: full-slate context. For every base column of the tsf20 cache and the Q11 exposure columns (derived
_dmax/_rk/_ev* columns and per-event-constant columns skipped), add the event mean, std and max over the 10
candidates, and the candidate's z-score within the slate. Residual over the tsfx24g exposure bag (r6b_gate).
Leak: same-slate features only (available at eval).
Arms: ms (mean+std), msx (mean+std+max), full (mean+std+max+z), z (z only).  ARMS=ms,full python r6b_q9.py
"""
import os
import re

import numpy as np

from r6b_gate import gate, load_base

F32 = np.float32

if __name__ == "__main__":
    B = load_base()
    X, cols, Q11 = B["X"], B["cols"], B["Q11"]
    src = {c: X[:, j] for j, c in enumerate(cols)}
    src.update({k: v for k, v in Q11.items()})
    der = re.compile(r"(_dmax|_rk|_evmax|_evlse|_evmean|_evmin)$")
    feats = {"mean": {}, "std": {}, "max": {}, "z": {}}
    nskip = 0
    for c, v in src.items():
        if der.search(c):
            continue
        V = np.asarray(v, np.float64).reshape(-1, 10)
        sd = np.nanstd(V, 1)
        if np.nanmean(sd) < 1e-7 or np.nanmean(sd > 1e-9) < 0.05:
            nskip += 1; continue
        mu = np.nanmean(V, 1)
        feats["mean"][c + "_sm"] = np.repeat(mu, 10).astype(F32)
        feats["std"][c + "_ss"] = np.repeat(sd, 10).astype(F32)
        feats["max"][c + "_sx"] = np.repeat(np.nanmax(V, 1), 10).astype(F32)
        feats["z"][c + "_sz"] = ((V - mu[:, None]) / (sd[:, None] + 1e-6)).ravel().astype(F32)
    print(f"Q9: {len(feats['mean'])} varying base columns, {nskip} per-event constant skipped", flush=True)
    m = lambda *ks: {k: v for g in ks for k, v in feats[g].items()}
    arms = {"ms": m("mean", "std"), "msx": m("mean", "std", "max"), "full": m("mean", "std", "max", "z"),
            "z": m("z")}
    sel = os.environ.get("ARMS")
    if sel:
        arms = {a: v for a, v in arms.items() if a in sel.split(",")}
    gate(arms, "q9", B=B)
