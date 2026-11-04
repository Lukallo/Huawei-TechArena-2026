#!/usr/bin/env python3
"""mia: GRID A Rocchio-pool DEDUP check (Marsellus 03:20, from the 03:23 leak-audit blocker). One command for box1:

  FINAL=<box3 FINAL va score .npy, pool va_rowidx order> python box/mia_dedup_check.py

What it does. box1's own code (box/box1_r153_cols.py and box/box1_gridA2.py) is exec'd unchanged except for:
  (a) one hook line after the Rocchio pool line `cu = np.r_[hu[hk], ...]`;
  (b) the r153 OUT dir, redirected to box/work/mia_dedup.
Every patch target is asserted to occur exactly once. The scripts run once per pool MODE:
  orig : the current pool (hook is a no-op) -> must reproduce the registered columns (corr printed when OLDDIR files exist)
  uniq : np.unique on (user, item, ts) over the whole pool (history entries h_ts < cut + label clicks < cut)
  cut  : history entries ONLY from events < cut OR the scored events themselves (va rows' events / eval events, i.e. the
         histories visible at prediction time), then np.unique on (u, i, ts). This is the symmetric, future-free pool.
Columns compared per mode vs orig (va and ev): gA5's 3 taste_r25 stack columns, the gA5 composite (zs of the GG-weighted 5),
anti10 ADD (box1_r153anti10), and lean-3's T3 = gA2 T3_i_age x h_len [E] (va only; gridA2 has no ev side).
Gate of each NEW column as a SWAP on box3's FINAL score:
  SWAP = FINAL − w_old * old + g * new
  w_old = the FINAL weights (box4_final_2ndgate): gA5 0.0375, anti10 0.0175, T3 −0.0125 (env W_GA5 / W_ANTI / W_T3).
  g is picked per train half on GRID (which includes w_old). House halves = rng(0), 2 reps x 2 (box3_bundle).
  Report: select {0,1} / confirm {2,3} deltas vs FINAL, the fixed-g delta (g = w_old, i.e. a pure rebuild with no refit), and
  the stitched confirm-half 1000-event bootstrap P / p10. Plus an ALL row: every component rebuilt at once at fixed weights.
Env: MODES=uniq,cut   TAU=10   GRIDA=box/box1_gridA2.py   OLDDIR=box/work/gridA/up (registered gA5 files, optional)
     ANTI_OLD=<registered anti10 va .npy, optional>   T3_OLD=<registered gA2 T3 va .npy, optional>
Read-only apart from box/work/mia_dedup (r153's own column dumps per mode).
"""
import os
import re
import sys

import numpy as np
from sklearn.metrics import roc_auc_score as AUC

C4, C7 = 1737676800, 1737936000
MODES = ["orig"] + [m for m in os.environ.get("MODES", "uniq,cut").split(",") if m]
FINAL = np.load(os.environ["FINAL"]).astype(np.float64).ravel()
W_OLD = {"gA5": float(os.environ.get("W_GA5", 0.0375)), "anti10": float(os.environ.get("W_ANTI", 0.0175)), "T3": float(os.environ.get("W_T3", -0.0125))}
OUTD = "box/work/mia_dedup"; os.makedirs(OUTD, exist_ok=True)
T = np.load("data/train.npz"); EVF = np.load("data/eval.npz")
nT = len(T["e_ts"]); T_hev = np.repeat(np.arange(nT), np.diff(T["h_off"])); T_hts_ev = T["e_ts"][T_hev]
nE_hist = int(np.diff(EVF["h_off"]).sum())
CUR = {"mode": "orig"}; STATS = []


def pool(cu, ci, ct, hk, cut, scored_ev):
    """hook: cu/ci/ct = history part (hu[hk] ...) followed by label clicks; returns the pool for CUR['mode']."""
    m = CUR["mode"]
    if m == "orig":
        return cu, ci, ct
    nh = int(hk.sum())
    if m == "cut":
        if len(hk) == len(T_hev):                       # va side: train histories only
            keep_full = (T_hts_ev < cut) | np.isin(T_hev, scored_ev)
        else:                                           # ev side: train histories then eval histories (all scored)
            assert len(hk) == len(T_hev) + nE_hist, (len(hk), len(T_hev), nE_hist)
            keep_full = np.r_[T_hts_ev < cut, np.ones(nE_hist, bool)]
        keep = np.r_[keep_full[hk], np.ones(len(cu) - nh, bool)]
        cu, ci, ct = cu[keep], ci[keep], ct[keep]; nh = int(keep[:nh].sum())
    hkey = np.unique(np.stack([cu[:nh], ci[:nh], ct[:nh]], 1), axis=0)
    lab = np.stack([cu[nh:], ci[nh:], ct[nh:]], 1)
    k = np.unique(np.r_[np.stack([cu, ci, ct], 1)], axis=0)
    # how many label clicks also sit in the history part with the SAME ts (if ~0, ts conventions differ and uniq can't merge them)
    both = len(np.unique(lab, axis=0)) + len(hkey) - len(k)
    STATS.append(f"[{m} cut {cut}] pool rows {len(cu):,} -> unique {len(k):,}; label clicks {len(lab):,}, of which also in history with equal ts {both:,}")
    return k[:, 0], k[:, 1], k[:, 2]


def run_patched(path, subs, extra_globals):
    src = open(path).read()
    for old, new in subs:
        assert src.count(old) == 1, f"{path}: patch target found {src.count(old)} times: {old[:80]}"
        src = src.replace(old, new)
    g = {"__name__": "mia_patched", "__file__": path, "__mia_pool__": pool, **extra_globals}
    exec(compile(src, path, "exec"), g)
    return g


R153_POOL = 'cu = np.r_[hu[hk], r_u[cl]]; ci = np.r_[hi[hk], r_i[cl]]; ct = np.r_[ht[hk], rt[cl]]'
R153_HOOK = R153_POOL + '\n    cu, ci, ct = __mia_pool__(cu, ci, ct, hk, cut, ev)'
GA_POOL = 'ct = np.r_[T["h_ts"][hk], rt[pre & (r_c == 1)]]'
GA_HOOK = GA_POOL + '\ncu, ci, ct = __mia_pool__(cu, ci, ct, hk, C4, r_ev[vri])'
GRIDA = os.environ.get("GRIDA", "box/box1_gridA2.py")
STACK3 = ["taste_r25_x_i_lclk_W", "taste_r25_x_u_lev_W", "taste_r25_x_u_hc_E"]

cols = {}
for m in MODES:
    CUR["mode"] = m; print(f"\n===== MODE {m}: box1_r153_cols.py (TAU {os.environ.get('TAU', '10')}) =====", flush=True)
    g = run_patched("box/box1_r153_cols.py", [(R153_POOL, R153_HOOK), ('OUT = "box/work/gridA/up153"', f'OUT = "{OUTD}/{m}"')], {})
    c = {f"{k}_{s}": D[k] for k in STACK3 for s, D in (("va", g["CV"]), ("ev", g["CE"]))}
    c.update({"gA5_va": g["bv"], "gA5_ev": g["be"], "anti10_va": g["rv"], "anti10_ev": g["re_"]})
    print(f"===== MODE {m}: {GRIDA} T3_i_age x h_len [E] =====", flush=True)
    os.environ.setdefault("BASE", os.environ["FINAL"])            # gridA2's top level loads a base; any va-length file works
    ga = run_patched(GRIDA, [(GA_POOL, GA_HOOK)], {})
    c["T3_va"] = np.asarray(ga["column"]("T3_i_age", "h_len", "E"), dtype=np.float64)
    cols[m] = c
for s in STATS:
    print(s)

# ---- reproduction check of the orig run vs registered files
od = os.environ.get("OLDDIR", "box/work/gridA/up")
reg = {f"{k}_{s}": f"{od}/box1_gA_{k}_{s}.npy" for k in STACK3 for s in ("va", "ev")}
if os.environ.get("ANTI_OLD"): reg["anti10_va"] = os.environ["ANTI_OLD"]
if os.environ.get("T3_OLD"): reg["T3_va"] = os.environ["T3_OLD"]
print("\n== orig vs registered files (reproduction) ==")
for k, p in reg.items():
    if os.path.exists(p):
        r = np.load(p).astype(np.float64).ravel(); o = cols["orig"][k]
        print(f"  {k:28s} corr {np.corrcoef(o, r)[0, 1]:.6f}  max|d| {np.abs(o - r).max():.2e}  ({os.path.basename(p)})")
    else:
        print(f"  {k:28s} (no registered file at {p})")

print("\n== new vs orig, per column ==")
for m in MODES[1:]:
    for k in cols["orig"]:
        o, nw = cols["orig"][k], cols[m][k]
        print(f"  [{m:4s}] {k:28s} corr {np.corrcoef(o, nw)[0, 1]:.6f}  max|d| {np.abs(o - nw).max():.3f}  sd(new−old) {np.std(nw - o):.4f}")

# ---- SWAP gate on FINAL
y = np.load("adx/pool_rg/pool_r6_rg.npz")["y_va"].astype(int); N = len(y); E = N // 10; assert len(FINAL) == N
rng = np.random.default_rng(0); halves = []
for _ in range(2):
    h = np.repeat(rng.random(E) < 0.5, 10); halves += [h, ~h]
GRID = np.round(np.arange(-0.04, 0.0801, 0.0025), 4)
_r = np.random.default_rng(1); BW = [np.repeat(np.bincount(_r.integers(0, E, E), minlength=E).astype(float), 10) for _ in range(1000)]


def wauc(sc, w):
    o_ = np.argsort(sc, kind="mergesort"); _, inv = np.unique(sc[o_], return_inverse=True)
    wp = np.bincount(inv, w[o_] * y[o_]); wn = np.bincount(inv, w[o_] * (1 - y[o_])); cn = np.cumsum(wn) - wn
    return float(((cn + 0.5 * wn) * wp).sum() / (wp.sum() * wn.sum()))


def gate(label, swap_fn, fixed):
    ds, gs, st = [], [], FINAL.copy()
    for h in range(4):
        tr, te = halves[h], ~halves[h]
        g = max(GRID, key=lambda v: AUC(y[tr], swap_fn(v)[tr])); s = swap_fn(g)
        ds.append(AUC(y[te], s[te]) - AUC(y[te], FINAL[te])); gs.append(float(g))
        if h >= 2: st[te] = s[te]
    ds = np.array(ds); sf = fixed()
    dfix = np.array([AUC(y[~halves[h]], sf[~halves[h]]) - AUC(y[~halves[h]], FINAL[~halves[h]]) for h in range(4)])
    bs = np.array([wauc(st, w) - wauc(FINAL, w) for w in BW])
    print(f"  {label:34s} refit: select [{ds[0]*1e5:+.1f} {ds[1]*1e5:+.1f}] confirm [{ds[2]*1e5:+.1f} {ds[3]*1e5:+.1f}]e-5 mean {ds.mean():+.6f} "
          f"g {gs} conf-boot P {(bs > 0).mean():.3f} p10 {np.percentile(bs, 10):+.6f} | fixed-g mean {dfix.mean():+.6f} "
          f"[{' '.join(f'{x*1e5:+.1f}' for x in dfix)}]e-5", flush=True)


print("\n== SWAP gate on FINAL (delta vs FINAL; refit g per train half, and fixed g = FINAL's weight) ==")
O = cols["orig"]
for m in MODES[1:]:
    Nw = cols[m]
    for comp in ("gA5", "anti10", "T3"):
        w = W_OLD[comp]; old, new = O[f"{comp}_va"], Nw[f"{comp}_va"]
        gate(f"[{m}] {comp} (w_old {w:+g})", lambda v, w=w, old=old, new=new: FINAL - w * old + v * new,
             lambda w=w, old=old, new=new: FINAL - w * old + w * new)
    allfix = lambda: FINAL + sum(W_OLD[c] * (Nw[f"{c}_va"] - O[f"{c}_va"]) for c in W_OLD)
    gate(f"[{m}] ALL 3 rebuilt (gA5 refit g)", lambda v: allfix() - W_OLD["gA5"] * Nw["gA5_va"] + v * Nw["gA5_va"], allfix)
print("\nRead: if the 'cut' rebuild keeps the gain (fixed-g mean ~0 or +, refit confirm halves +), the components are safe as is or "
      "should be rebuilt with the cut pool; a clear fixed-g LOSS means part of the gain came through the post-cut pool.")
