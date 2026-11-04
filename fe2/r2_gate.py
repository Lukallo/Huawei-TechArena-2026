"""R2 gate: r8_gate rider/family logic, reported under plain val, eval-weighted val (fe2/r2_w.npz), long-gap val (gap>=1d), and d6.
  python fe2/r2_gate.py NAME COL_VA.npy [COL_D6.npy] [mode=rider|family]
w is picked by grid on training folds (4 event folds x 2 seeds) under the same metric that is reported."""
import sys, numpy as np
from scipy.stats import rankdata, norm
from sklearn.metrics import roc_auc_score as A
z = np.load("data/r8/pool_r6_rg.npz"); t = np.load("data/train.npz"); W = np.load("fe2/r2_w.npz"); F = np.load("fe2/r2_feats.npz")
def prep(base, col, mode):
    c = np.nan_to_num(col.astype(float), nan=np.nanmean(col))
    if mode == "family":
        rb, rc = rankdata(base) / len(base), rankdata(c) / len(c); return np.linspace(0, .6, 25), lambda w, m: (1 - w) * rb[m] + w * rc[m]
    pb = norm.ppf((rankdata(base) - .5) / len(base)); zc = (c - c.mean()) / c.std(); return np.linspace(-.15, .15, 31), lambda w, m: pb[m] + w * zc[m]
def gate(y, base, col, ev, sw, mode):
    G, s = prep(base, col, mode); ue = np.unique(ev); d = []
    for seed in (7, 11):
        f = np.random.default_rng(seed).integers(0, 4, len(ue))[np.searchsorted(ue, ev)]
        for k in range(4):
            tr, te = f != k, f == k
            w = G[int(np.argmax([A(y[tr], s(g, tr), sample_weight=None if sw is None else sw[tr]) for g in G]))]
            d.append(A(y[te], s(w, te), sample_weight=None if sw is None else sw[te]) - A(y[te], s(0., te), sample_weight=None if sw is None else sw[te]))
    d = np.array(d); return f"{d.mean():+.6f} {int((d > 0).sum())}/8"
def run(name, cva, cd6=None, mode="rider"):
    ridx = z["va_rowidx"]; y = z["y_va"].astype(int); ev = t["r_ev"][ridx]; b = np.load("data/r8/box2_PROBE_P5_va.npy").astype(float)
    k = np.searchsorted(F["va_evs"], ev); lg = F["va_gap"][k] >= 1
    out = [f"{name} ({mode}) va {gate(y, b, cva, ev, None, mode)}", f"vaW {gate(y, b, cva, ev, W['w_va'], mode)}",
           f"va_gap>=1d {gate(y[lg], b[lg], cva[lg], ev[lg], None, mode)}"]
    if cd6 is not None:
        r6 = np.load("data/r8/d6/box5_d6_rows.npy"); y6 = t["r_click"][r6].astype(int); e6 = t["r_ev"][r6]; b6 = np.load("data/r8/d6/lev2_d6base_v3.npy").astype(float)
        out += [f"d6 {gate(y6, b6, cd6, e6, None, mode)}", f"d6W {gate(y6, b6, cd6, e6, W['w_d6'], mode)}"]
    line = " | ".join(out); print(line, flush=True); return line
if __name__ == "__main__":
    a = sys.argv; run(a[1], np.load(a[2]), np.load(a[3]) if len(a) > 3 and a[3] != "-" else None, a[4] if len(a) > 4 else "rider")
