#!/usr/bin/env python3
"""Adversarial releases for venue/diagnose.py (PR #46), winston's final review round. Synthetic only.

    python venue_breaktests/diag_cases.py OUTDIR
    python venue/diagnose.py OUTDIR/fastest_bots.parquet --no-refit         # expect: DEFAULT mask (was SWITCH r0)
    python venue/diagnose.py OUTDIR/value_is_popularity.parquet --no-refit  # expect: no automatic value switch

fastest_bots: 3 agents, faster answer credited on collisions, speed order flips, but we collide on only ~15% of
  requests (bot rivals). market-v3's C grid: under 'fastest wins' with bots, laneA_mask >= baseline and r0 popularity
  collapses (0.06-0.10 vs 0.40-0.62), so the right setting is mask, not r0.
value_is_popularity: a `value` column that is each item's play count: constant per item, >= 0, full coverage, not
  credit, so every automatic test passes, but it is not a scored item value.
"""
import os
import sys

import numpy as np
import polars as pl

out = sys.argv[1]
os.makedirs(out, exist_ok=True)
rng = np.random.default_rng(0)
rows = []
agents = ["self", "rival_A", "rival_B"]
for q in range(6000):
    items = rng.integers(0, 500, 3)
    if rng.random() < 0.15:
        items[1] = items[0]
    if rng.random() < 0.10:
        items[2] = items[1]
    lat = rng.gamma(2.0, [0.5, 0.4, 0.6])
    chosen = int(items[rng.integers(0, 3)]) if rng.random() < 0.6 else -1
    holders = [i for i in range(3) if items[i] == chosen]
    win = min(holders, key=lambda i: lat[i]) if holders else None
    for i, a in enumerate(agents):
        rows.append(dict(request_id=f"q{q}", user_id=q, round=1, agent=a, item_id=int(items[i]), response=int(win == i),
                         reward=float(win == i), chosen_item=chosen, latency=float(lat[i])))
pl.DataFrame(rows).write_parquet(os.path.join(out, "fastest_bots.parquet"))
rng = np.random.default_rng(1)
rows = []
pop = rng.zipf(1.6, 500).astype(float)
for q in range(6000):
    items = rng.choice(500, 3, replace=False, p=pop / pop.sum())
    chosen = int(items[rng.integers(0, 3)]) if rng.random() < 0.5 else -1
    for i, a in enumerate(agents):
        rows.append(dict(request_id=f"q{q}", user_id=q, round=1, agent=a, item_id=int(items[i]),
                         response=int(items[i] == chosen), chosen_item=chosen, value=float(pop[items[i]])))
pl.DataFrame(rows).write_parquet(os.path.join(out, "value_is_popularity.parquet"))
print("wrote", out)
