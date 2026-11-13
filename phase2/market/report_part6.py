#!/usr/bin/env python3
"""Part 6 decision (SWEEP_PREREG.md part 6, PR #61): laneA_choice vs laneA under the pre-registered pass rule.

  python phase2/market/report_part6.py DIR/rows.parquet [--cand laneA_choice] [--ctrl laneA_s1]
"""
from __future__ import annotations

import argparse

import numpy as np
import polars as pl


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("rows")
    ap.add_argument("--cand", default="laneA_choice")
    ap.add_argument("--ctrl", default="laneA_s1")
    ap.add_argument("--others", default="laneA_clickcond")
    x = ap.parse_args()
    r = pl.read_parquet(x.rows)
    v = r.group_by("world", "seed", "policy").agg(pl.col("cond_share").mean().alias("v"))
    V = {(w, s, p): val for w, s, p, val in v.iter_rows()}
    worlds = sorted(r["world"].unique().to_list())

    def d(w, seeds, p):
        return np.array([V[(w, s, p)] - V[(w, s, "laneA")] for s in seeds if (w, s, p) in V and (w, s, "laneA") in V])

    halves = {"select": (0, 1, 2), "confirm": (3, 4, 5)}
    allseeds = (0, 1, 2, 3, 4, 5)
    pols = [x.cand, x.ctrl] + [p for p in x.others.split(",") if p]
    print(f"| world | laneA (6 seeds) | " + " | ".join(f"{p} − laneA sel / conf" for p in pols) + " |")
    print("|---|---|" + "---|" * len(pols))
    for w in worlds:
        base = np.mean([V[(w, s, "laneA")] for s in allseeds if (w, s, "laneA") in V])
        cells = []
        for p in pols:
            a, b = d(w, halves["select"], p), d(w, halves["confirm"], p)
            cells.append(f"{a.mean():+.4f} / {b.mean():+.4f}")
        print(f"| {w} | {base:.3f} | " + " | ".join(cells) + " |")
    print()
    res = {}
    for p in pols:
        out = {}
        for h, seeds in halves.items():
            ms = [d(w, seeds, p) for w in worlds]
            med = float(np.median([m.mean() for m in ms]))
            zs = [(m.mean() / (m.std(ddof=1) / np.sqrt(len(m))) if m.std(ddof=1) > 0 else 0.0, m.mean(), w)
                  for m, w in zip(ms, worlds)]
            worst = min(zs)
            below = [w for (m, w) in zip(ms, worlds) if m.mean() < -2 * m.std(ddof=1) / np.sqrt(len(m))]
            out[h] = (med, worst, below)
        gain = float(np.median([d(w, allseeds, p).mean() for w in worlds]))
        res[p] = (out, gain)
    noise = float(np.median([abs(d(w, allseeds, x.ctrl).mean()) for w in worlds]))
    for p, (out, gain) in res.items():
        s, c = out["select"], out["confirm"]
        r1 = s[0] > 0 and c[0] > 0
        r2 = not s[2] and not c[2]
        r3 = gain >= 2 * noise
        print(f"- **{p}**: median Δ select {s[0]:+.4f}, confirm {c[0]:+.4f} (rule 1 {'ok' if r1 else 'FAIL'}); "
              f"worlds < −2 SE: select {s[2] or 'none'}, confirm {c[2] or 'none'} (rule 2 {'ok' if r2 else 'FAIL'}); "
              f"worst z select {s[1][0]:+.1f} ({s[1][2]}), confirm {c[1][0]:+.1f} ({c[1][2]}); "
              f"6-seed gain {gain:+.4f} vs 2 × noise {2 * noise:.4f} (rule 3 {'ok' if r3 else 'FAIL'}) -> "
              f"**{'PASS' if (r1 and r2 and r3) else 'FAIL'}**")
    print(f"- noise = median over worlds of |6-seed mean({x.ctrl} − laneA)| = {noise:.4f}")


if __name__ == "__main__":
    main()
