#!/usr/bin/env python3
"""fm-discoverer round 4, D4d: does the val gate measure what eval rewards?  Eval's cohort mix differs from VAL_DAY=4
(new users 0.46x, delay >= 48 h 2.03x, delays to 168 h).  Re-weight val events to the eval cell mix
(delay bin x h_len bin x new-user flag; eval delays >= 72 h fall into the 48-72 h val cell) and read the A1 gain, the F9
recency OOF and the control blend as WEIGHTED global AUC deltas on the same 4 user folds (fm_d3_common.Gate folds).
Also the cell table: where A1's gain comes from, val share vs eval share.  Labels: val labels only, nothing fitted.  0.6 GB, 1 min.
"""
import sys
import os as _os; _FMR = _os.environ.get("FM_ROOT") or _os.path.abspath(_os.path.join(_os.path.dirname(_os.path.abspath(__file__)), "../../..")); _FMP = _os.environ.get("FM_POOL_DIR") or _os.path.abspath(_os.path.join(_FMR, "..", "fm_pool"))  # portable paths: FM_ROOT, FM_POOL_DIR
sys.path.insert(0, (_FMR + "/docs/LOOP_feinmaster/diag"))
import numpy as np
from fm_d3_common import *                       # noqa
from fm_cohorts import POOL, W0, rk

C7 = T0 + 7 * DAY
_z = np.load(f"{ROOT}/data/train.npz")
T = {k: _z[k] for k in ("r_ev", "r_user", "r_item", "e_user", "e_ts", "h_off")}
y, ri, blend, s0 = load_a1(); n = len(y); E = n // 10
coh, cv = val_cohorts(T, ri); uimp, hl, dh = cv["uimp"], cv["hl"], cv["dh"]
Ez = np.load(f"{ROOT}/data/eval.npz", allow_pickle=True)
dh_ev = (Ez["e_ts"] - C7) / 3600.0; ho = Ez["h_off"]; hl_ev = ho[1:] - ho[:-1]
ui_ev = np.bincount(T["r_user"], minlength=int(T["r_user"].max()) + 1)[Ez["e_user"]]
DB = [0, 12, 24, 48, 1e9]; HB = [0, 1, 5, 10, 20, 21]


def cell(d, h, u):
    return np.digitize(d, DB[1:-1]) * 100 + np.digitize(h, HB[1:-1]) * 10 + (u == 0)


cv_va = cell(dh.reshape(-1, 10)[:, 0], hl.reshape(-1, 10)[:, 0], uimp.reshape(-1, 10)[:, 0])
cv_ev = cell(dh_ev, hl_ev, ui_ev)
cells = np.unique(np.r_[cv_va, cv_ev])
sh_va = np.array([(cv_va == c).mean() for c in cells]); sh_ev = np.array([(cv_ev == c).mean() for c in cells])
w_cell = dict(zip(cells, np.where(sh_va > 0, sh_ev / np.maximum(sh_va, 1e-9), 0)))
w_ev = np.array([w_cell[c] for c in cv_va]); w = np.repeat(w_ev, 10)
print(f"cells {len(cells)}; weight quantiles 10/50/90/max {np.round(np.percentile(w_ev, [10, 50, 90, 100]), 2)}; eval cells unseen on val: "
      f"{[c for c in cells if (cv_va == c).sum() == 0]} (eval share {sh_ev[sh_va == 0].sum():.4f})")
print(f"eval-weighted val cohort shares: new user {np.average(uimp.reshape(-1, 10)[:, 0] == 0, weights=w_ev):.4f} (eval {np.mean(ui_ev == 0):.4f}), "
      f"delay >= 48 h {np.average(dh.reshape(-1, 10)[:, 0] >= 48, weights=w_ev):.4f} (eval {np.mean(dh_ev >= 48):.4f}), "
      f"h 1-4 {np.average((hl.reshape(-1, 10)[:, 0] >= 1) & (hl.reshape(-1, 10)[:, 0] <= 4), weights=w_ev):.4f} (eval {np.mean((hl_ev >= 1) & (hl_ev <= 4)):.4f})")

z = np.load(POOL)
cands = {
    "A1 exporesid (fixed g)": s0,
    "F9 recency OOF (A1 + rec96)": np.load(f"{ROOT}/data/fm_d3_geom2_best_va.npy"),
    "F1 old-level only (g1 cen(ex_cos))": np.load(f"{ROOT}/data/fm_f1_oldlvl_va.npy"),
    "rglgb alone": rk(z["va_rglgb"]),
    "blend without rglgb": rk(sum(W0[k] * rk(z[f"va_{k}"]) for k in W0 if k != "rglgb")),
}
G = Gate(y, blend, E)
print(f"\nbase blend: AUC {AUC(y, blend):.5f}, eval-weighted {AUC(y, blend, sample_weight=w):.5f}; A1 {AUC(y, s0):.5f} / {AUC(y, s0, sample_weight=w):.5f}")
print("deltas vs the blend, 4 user folds: unweighted | eval-weighted")
for name, sc in cands.items():
    du = np.array([AUC(y[G.fold == f], sc[G.fold == f]) - G.base[f] for f in range(4)])
    dw = np.array([AUC(y[G.fold == f], sc[G.fold == f], sample_weight=w[G.fold == f]) - AUC(y[G.fold == f], blend[G.fold == f], sample_weight=w[G.fold == f]) for f in range(4)])
    print(f"  {name:36s} {du.mean():+.6f} {np.round(du, 5)} | {dw.mean():+.6f} {np.round(dw, 5)} ({(dw > 0).sum()}/4)")
d_rec = cands["F9 recency OOF (A1 + rec96)"]
du = np.array([AUC(y[G.fold == f], d_rec[G.fold == f]) - AUC(y[G.fold == f], s0[G.fold == f]) for f in range(4)])
dw = np.array([AUC(y[G.fold == f], d_rec[G.fold == f], sample_weight=w[G.fold == f]) - AUC(y[G.fold == f], s0[G.fold == f], sample_weight=w[G.fold == f]) for f in range(4)])
print(f"  {'F9 increment over A1':36s} {du.mean():+.6f} {np.round(du, 5)} | {dw.mean():+.6f} {np.round(dw, 5)} ({(dw > 0).sum()}/4)")

# item-side mismatch (fm_d4_items.out): rows whose item has < 5 pre-cutoff clicks are 41% of val rows but 19% of eval rows.
# Row weight = event weight x (eval share / val share of the item pre-cutoff click bin), bins 0 / 1-4 / 5-19 / 20+.
r_ts = T["e_ts"][T["r_ev"]]; r_item = T["r_item"].astype(np.int64); NI = int(r_item.max()) + 1
clk4 = np.bincount(r_item[r_ts < T0 + 4 * DAY], weights=_z["r_click"][r_ts < T0 + 4 * DAY], minlength=NI)
clk7 = np.bincount(r_item, weights=_z["r_click"], minlength=NI)
IB = [1, 5, 20]
ib_va = np.digitize(clk4[r_item[ri]], IB); ib_ev = np.digitize(clk7[Ez["r_item"].astype(np.int64)], IB)
w_item = np.array([np.mean(ib_ev == b) / max(np.mean(ib_va == b), 1e-9) for b in range(4)])
print(f"\nitem-bin row weights (eval share / val share, clicks 0 / 1-4 / 5-19 / 20+): {np.round(w_item, 3)}")
w2 = w * w_item[ib_va]
print(f"base blend eval-weighted (event x item) {AUC(y, blend, sample_weight=w2):.5f}; A1 {AUC(y, s0, sample_weight=w2):.5f}")
print("deltas vs the blend, 4 user folds, event x item eval weights:")
for name, sc in cands.items():
    dw = np.array([AUC(y[G.fold == f], sc[G.fold == f], sample_weight=w2[G.fold == f]) - AUC(y[G.fold == f], blend[G.fold == f], sample_weight=w2[G.fold == f]) for f in range(4)])
    print(f"  {name:36s} {dw.mean():+.6f} {np.round(dw, 5)} ({(dw > 0).sum()}/4)")
dw = np.array([AUC(y[G.fold == f], d_rec[G.fold == f], sample_weight=w2[G.fold == f]) - AUC(y[G.fold == f], s0[G.fold == f], sample_weight=w2[G.fold == f]) for f in range(4)])
print(f"  {'F9 increment over A1':36s} {dw.mean():+.6f} {np.round(dw, 5)} ({(dw > 0).sum()}/4)")
# item-weight only (no event re-weighting)
w3 = w_item[ib_va]
dw = np.array([AUC(y[G.fold == f], s0[G.fold == f], sample_weight=w3[G.fold == f]) - AUC(y[G.fold == f], blend[G.fold == f], sample_weight=w3[G.fold == f]) for f in range(4)])
print(f"  {'A1, item weights only':36s} {dw.mean():+.6f} {np.round(dw, 5)} ({(dw > 0).sum()}/4)")

print("\ncell table (delay bin, h_len bin, new): val share | eval share | within AUC blend -> A1 | row AUC inside cell blend -> A1 | click events")
DBn = ["0-12", "12-24", "24-48", "48+"]; HBn = ["h0", "h1-4", "h5-9", "h10-19", "h20"]
for c in cells:
    mv = cv_va == c
    if mv.sum() < 30:
        print(f"  {DBn[c // 100]:6s} {HBn[(c // 10) % 10]:7s} {'new' if c % 10 else 'old':4s} val {sh_va[cells == c][0]:.4f} eval {sh_ev[cells == c][0]:.4f}  (val events {mv.sum()})")
        continue
    mr = np.repeat(mv, 10)
    print(f"  {DBn[c // 100]:6s} {HBn[(c // 10) % 10]:7s} {'new' if c % 10 else 'old':4s} val {sh_va[cells == c][0]:.4f} eval {sh_ev[cells == c][0]:.4f} "
          f"within {within_auc(blend, y, mr):.4f} -> {within_auc(s0, y, mr):.4f} ({within_auc(s0, y, mr) - within_auc(blend, y, mr):+.4f}) "
          f"row {AUC(y[mr], blend[mr]):.4f} -> {AUC(y[mr], s0[mr]):.4f}  clicks {int(y[mr].sum())}")
say("done")
