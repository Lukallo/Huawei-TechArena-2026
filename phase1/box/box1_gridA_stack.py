#!/usr/bin/env python3
"""box1 GRID A stacking: greedy forward selection of non-redundant GRID A winners as joint offsets on a base (P5 or P6).
Select on house rep 0 (halves 0, 1): at each step, each remaining column's g is picked on the train half GIVEN the columns already in
(grid), scored on the test half; add the column with the best mean select-test gain if it improves by > 1e-6. Confirm on rep 1 (halves
2, 3): refit the g's in the selected order on each train half, report test deltas + confirm-halves bootstrap P.
  python box/box1_gridA_stack.py <base_va.npy> <tag> [NPROC]
"""
import sys, numpy as np
from multiprocessing import Pool
from sklearn.metrics import roc_auc_score
G = [-0.03, -0.02, -0.015, -0.01, -0.005, 0.0, 0.005, 0.01, 0.015, 0.02, 0.03, 0.04]
D = "box/work/gridA"
CANDS = ["taste_r25_x_i_lclk_W", "taste_sph_x_i_ctr_W", "taste_r25_x_u_lev_W", "i_lastclk_x_i_lastclk_E", "taste_b14_x_h_len_W", "taste_sph_x_u_hc_E",
         "taste_sph_x_i_lclk_W", "taste_b14_x_i_lclk_W", "taste_r25_x_i_ctr_W", "taste_sph_x_u_lev_W", "taste_r25_x_u_hc_E"]
Z = np.load("adx/pool_rg/pool_r6_rg.npz"); y = Z["y_va"].astype(int); n = len(y); E = n // 10
base = np.load(sys.argv[1]).ravel().astype(float); TAG = sys.argv[2]
C = {}
for c in CANDS:
    try: C[c] = np.load(f"{D}/win_{c}_va.npy").astype(float)
    except FileNotFoundError: pass
rng = np.random.default_rng(0); halves = [np.repeat(rng.random(E) < 0.5, 10) for _ in range(2)]
def fit_cols(cur, tr, cols):
    """g's for cols in order on train mask tr, starting from score cur; returns (score, gs)."""
    s = cur.copy(); gs = []
    for c in cols:
        g = max(G, key=lambda gg: roc_auc_score(y[tr], s[tr] + gg * C[c][tr])); s = s + g * C[c]; gs.append(g)
    return s, gs
def sel_gain(args):
    chosen, cand = args; out = []
    for side in (0, 1):
        tr = halves[0] if side == 0 else ~halves[0]; te = ~tr
        s, _ = fit_cols(base, tr, chosen + [cand]); out.append(roc_auc_score(y[te], s[te]) - roc_auc_score(y[te], base[te]))
    return cand, float(np.mean(out)), out
if __name__ == "__main__":
    chosen, best = [], 0.0
    with Pool(int(sys.argv[3]) if len(sys.argv) > 3 else 24) as pool:
        while True:
            rem = [c for c in C if c not in chosen]
            if not rem: break
            res = pool.map(sel_gain, [(chosen, c) for c in rem])
            c, g, parts = max(res, key=lambda r: r[1])
            if g <= best + 1e-6: break
            chosen.append(c); best = g; print(f"[{TAG}] step {len(chosen)}: + {c} -> select gain {g:+.6f} {np.round(parts, 6).tolist()}", flush=True)
    # confirm on rep 1
    dts, outs = [], base.copy()
    for side in (0, 1):
        tr = halves[1] if side == 0 else ~halves[1]; te = ~tr
        s, gs = fit_cols(base, tr, chosen); dts.append(roc_auc_score(y[te], s[te]) - roc_auc_score(y[te], base[te])); outs[te] = s[te]
        print(f"[{TAG}] confirm half {2 + side}: gs {gs} -> delta {dts[-1]:+.6f}", flush=True)
    def wauc(sc, w):
        o_ = np.argsort(sc, kind="mergesort"); u_, inv = np.unique(sc[o_], return_inverse=True)
        wp = np.bincount(inv, w[o_] * y[o_]); wn = np.bincount(inv, w[o_] * (1 - y[o_])); cn = np.cumsum(wn) - wn
        return float(((cn + 0.5 * wn) * wp).sum() / (wp.sum() * wn.sum()))
    g_ = np.random.default_rng(1); ds = np.array([wauc(outs, np.repeat(np.bincount(g_.integers(0, E, E), minlength=E).astype(float), 10)) - wauc(base, np.repeat(np.bincount(np.random.default_rng(1 + k).integers(0, E, E), minlength=E).astype(float), 10)) for k in range(0)]) if False else None
    Wb = [np.repeat(np.bincount(g_.integers(0, E, E), minlength=E).astype(float), 10) for _ in range(300)]
    ds = np.array([wauc(outs, w) - wauc(base, w) for w in Wb])
    print(f"[{TAG}] STACK {chosen}: select {best:+.6f} | confirm {np.mean(dts):+.6f} ({sum(d > 0 for d in dts)}/2) | confirm bootstrap P {(ds > 0).mean():.3f}, p10 {np.percentile(ds, 10):+.6f}", flush=True)
