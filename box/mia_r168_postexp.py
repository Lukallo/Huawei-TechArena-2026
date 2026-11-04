#!/usr/bin/env python3
"""mia R168 red-team test: SCORED-PERIOD (transductive) item exposure. Label-free, legal: the eval file itself shows which items the
system served right after the cut. A #1 team very plausibly uses 'how often is this item being shown NOW' (currently promoted /
trending), while every item feature in our stack is computed from labelled impressions BEFORE the cut (pipeline.py:150-172:
i_imp / i_clk / i_ctr / itb_ctr / i_ctr_2d, all on T['r_ts'] < c).

Per side, from that side's OWN scored slates only (va: the pool val rows = users' first events after C4; d6: box5_d6_rows = first
events after C6; ev: every eval.npz row = first events after C7), plus impressions < the side's cut:
  post_share(i) = n_scored_slots(i) / total scored slots                       (exposure share in the scored period)
  pre_share(i)  = n_impressions(i, last 2 days < cut) / total in that window   (recent pre-cut share)
  xs_lshare = log(post_share + eps)                       x_trend = log(post_share + eps) − log(pre_share + eps)
  xs_lcount = log1p(n_scored_slots(i))   (raw count, NOT comparable across sides: va ~3 days of first events, d6 1 day, ev ~7)
eps = 0.5 / total slots of that side (a half-slot prior), so unseen items aren't −inf. Shares are length-normalised by construction,
so the two share columns are comparable across sides; xs_lcount is reported only.
Outputs (float32) box/work/r168/mia_r168_<col>_{va,d6,ev}.npy, in pool va_rowidx / box5_d6_rows / eval.npz row order.
Pre-registered gate (declare before reading): each of xs_lshare / x_trend as an r95-style SPLIT add on P5 in box3_joint_p5.py
(COMPS='x=..._va.npy:split'), per-half bootstrap, PASS = both confirm > 0 AND P >= 0.85 AND p10 > 0; AND day 6 4-half > 0 on the
5-family d6 base (box5_r152_joint.py, A = f24 / R102 / W6b) with the d6 column. Report both columns, no picking.
  python box/mia_r168_postexp.py [--d6rows box/work/box5_r152/box5_d6_rows.npy]
"""
import argparse
import hashlib
import os

import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument("--data", default="data"); ap.add_argument("--pool", default="adx/pool_rg/pool_r6_rg.npz")
ap.add_argument("--d6rows", default="box/work/box5_r152/box5_d6_rows.npy"); ap.add_argument("--out", default="box/work/r168")
ap.add_argument("--prewin", type=float, default=2.0, help="pre-cut window in days for pre_share")
a = ap.parse_args(); os.makedirs(a.out, exist_ok=True)
T0, DAY, NI = 1737331200, 86400, 50000; C4, C6, C7 = T0 + 4 * DAY, T0 + 6 * DAY, T0 + 7 * DAY
T = np.load(f"{a.data}/train.npz"); E = np.load(f"{a.data}/eval.npz")
r_item = T["r_item"].astype(np.int64); r_ts = T["e_ts"][T["r_ev"]]


def cols(scored_items, cut):
    n_post = np.bincount(scored_items, minlength=NI).astype(float); tot = n_post.sum(); eps = 0.5 / tot
    pre = (r_ts < cut) & (r_ts >= cut - a.prewin * DAY); n_pre = np.bincount(r_item[pre], minlength=NI).astype(float)
    post_share = n_post / tot; pre_share = n_pre / max(n_pre.sum(), 1.0); eps_pre = 0.5 / max(n_pre.sum(), 1.0)
    i = scored_items
    return {"xs_lshare": np.log(post_share[i] + eps), "x_trend": np.log(post_share[i] + eps) - np.log(pre_share[i] + eps_pre),
            "xs_lcount": np.log1p(n_post[i])}, tot


sides = {}
vri = np.load(a.pool)["va_rowidx"].astype(np.int64); assert (r_ts[vri] >= C4).all()
sides["va"] = (r_item[vri], C4)
if os.path.exists(a.d6rows):
    d6 = np.load(a.d6rows).astype(np.int64); assert (r_ts[d6] >= C6).all() and (r_ts[d6] < C7).all(), "d6 rows must be in [C6, C7)"
    sides["d6"] = (r_item[d6], C6)
er = E["r_item"].astype(np.int64); assert (E["e_ts"][E["r_ev"]] >= C7).all()
sides["ev"] = (er, C7)
for sd, (items, cut) in sides.items():
    C, tot = cols(items, cut)
    for k, v in C.items():
        p = f"{a.out}/mia_r168_{k}_{sd}.npy"; np.save(p, v.astype(np.float32))
        print(f"{sd:2s} {k:9s} rows {len(v):,} slots {int(tot):,} mean {v.mean():+.3f} sd {v.std():.3f}  md5 {hashlib.md5(open(p, 'rb').read()).hexdigest()[:8]}")
print("R168 columns written (no labels read). Gate per the docstring's pre-registration.")
