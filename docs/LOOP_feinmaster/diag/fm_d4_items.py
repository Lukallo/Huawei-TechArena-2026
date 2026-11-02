#!/usr/bin/env python3
"""fm-discoverer round 4, D4e: item-side val -> eval mismatch.  Does the simulator introduce items over time (item cold
start), and is the eval week's share of cold / rare items different from VAL_DAY=4's?  Cold-item rows are where the taste
models have nothing and where the pool (and A1's exposure cosine) decide the order by other means.
  (1) item first-impression time distribution over the train week; items in eval slates with 0 train impressions / clicks;
      val target rows with 0 pre-C4 impressions / clicks; by delay bin;
  (2) val: blend and A1 within-event AUC / row AUC on rows whose item has < 5 / < 20 pre-C4 clicks, and pairs share;
  (3) eval: share of rows by item pre-cutoff click count bin vs val (what the val gate weights vs what eval holds).
Label use: pre-C4 train labels for item click counts (strictly before the cutoff); val labels only to read AUCs. 0.5 GB, 30 s.
"""
import sys
import os as _os; _FMR = _os.environ.get("FM_ROOT") or _os.path.abspath(_os.path.join(_os.path.dirname(_os.path.abspath(__file__)), "../../..")); _FMP = _os.environ.get("FM_POOL_DIR") or _os.path.abspath(_os.path.join(_FMR, "..", "fm_pool"))  # portable paths: FM_ROOT, FM_POOL_DIR
sys.path.insert(0, (_FMR + "/docs/LOOP_feinmaster/diag"))
import numpy as np
from fm_d3_common import *                       # noqa
from r5b_expo import NI

C4 = T0 + 4 * DAY; C7 = T0 + 7 * DAY
_z = np.load(f"{ROOT}/data/train.npz")
T = {k: _z[k] for k in ("r_ev", "r_user", "r_item", "r_click", "e_user", "e_ts", "h_off", "h_item", "h_ts")}
Ez = np.load(f"{ROOT}/data/eval.npz", allow_pickle=True)
y, ri, blend, s0 = load_a1(); n = len(y)
coh, cv = val_cohorts(T, ri); dh = cv["dh"]
r_ts = T["e_ts"][T["r_ev"]]; r_item = T["r_item"].astype(np.int64)
first_ts = np.full(NI, np.inf); np.minimum.at(first_ts, r_item, r_ts)
seen = np.isfinite(first_ts)
print(f"items with a train impression {seen.sum():,} / {NI:,}; history-only items (warm-up clicks, never shown in train) "
      f"{len(np.setdiff1d(np.unique(T['h_item']), np.where(seen)[0])):,}")
fd = (first_ts[seen] - T0) / DAY
print("  first-impression day of train items: " + " ".join(f"d{d}:{np.sum((fd >= d) & (fd < d + 1)):,}" for d in range(7)))
print("  impressions per item quantiles 10/50/90: " + str(np.percentile(np.bincount(r_item, minlength=NI)[seen], [10, 50, 90])))

def item_counts(cut):
    m = r_ts < cut
    return np.bincount(r_item[m], minlength=NI), np.bincount(r_item[m], weights=T["r_click"][m], minlength=NI)
imp4, clk4 = item_counts(C4); imp7, clk7 = item_counts(C7)
# warm-up history clicks add to the click evidence the taste models have (as the pool uses them)
hclk = np.bincount(T["h_item"][T["h_ts"] < T0].astype(np.int64), minlength=NI)   # all events' warm-up entries (dedup not needed for a share)
tgt_i = T["r_item"][ri].astype(np.int64); ev_i = Ez["r_item"].astype(np.int64)
dh_ev = np.repeat((Ez["e_ts"] - C7) / 3600.0, 10)
print("\n(1) cold items at prediction time")
print(f"  val rows: item 0 pre-C4 impressions {np.mean(imp4[tgt_i] == 0):.4f}, 0 pre-C4 clicks {np.mean(clk4[tgt_i] == 0):.4f}, "
      f"0 clicks incl. warm-up history {np.mean((clk4 + hclk)[tgt_i] == 0):.4f}")
print(f"  eval rows: item 0 train impressions {np.mean(imp7[ev_i] == 0):.4f}, 0 train clicks {np.mean(clk7[ev_i] == 0):.4f}, "
      f"0 clicks incl. warm-up history {np.mean((clk7 + hclk)[ev_i] == 0):.4f}")
DB = [(0, 12), (12, 24), (24, 48), (48, 72), (72, 96), (96, 120), (120, 169)]
print("  val  share of rows with item < 5 pre-cutoff clicks by delay bin: " + " ".join(f"{a}-{b}h:{np.mean(clk4[tgt_i][(dh >= a) & (dh < b)] < 5):.3f}" for a, b in DB[:4]))
print("  eval share of rows with item < 5 pre-cutoff clicks by delay bin: " + " ".join(f"{a}-{b}h:{np.mean(clk7[ev_i][(dh_ev >= a) & (dh_ev < b)] < 5):.3f}" for a, b in DB))
print("\n(2) val: blend / A1 on rows by item pre-C4 click count")
for lo, hi in ((0, 0), (1, 4), (5, 19), (20, 99), (100, 10 ** 9)):
    mk = (clk4[tgt_i] >= lo) & (clk4[tgt_i] <= hi)
    if mk.sum() < 100:
        continue
    # within-event AUC restricted to events whose CLICKED item falls in the bin vs the rest of its slate
    print(f"  clicks {lo:3d}-{hi:<10d} rows {mk.mean():.4f} (eval {np.mean((clk7[ev_i] >= lo) & (clk7[ev_i] <= hi)):.4f}) "
          f"row AUC blend {AUC(y[mk], blend[mk]):.4f} A1 {AUC(y[mk], s0[mk]):.4f}; CTR {y[mk].mean():.4f}")
print("\n(3) eval vs val: row share by item pre-cutoff click bin, and by pre-cutoff impression bin")
for lo, hi in ((0, 0), (1, 9), (10, 49), (50, 199), (200, 10 ** 9)):
    print(f"  imps {lo:3d}-{hi:<10d} val {np.mean((imp4[tgt_i] >= lo) & (imp4[tgt_i] <= hi)):.4f} eval {np.mean((imp7[ev_i] >= lo) & (imp7[ev_i] <= hi)):.4f}")
say("done")
