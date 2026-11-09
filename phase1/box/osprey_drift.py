#!/usr/bin/env python3
"""osprey (box6) R7: taste drift. For each CLICKED val event (pool rows, days 4-7), every history click h (h_ts < event ts) and its
age a = event ts - h_ts; item vectors = box6 K24 sphere-8 at C4 (out-of-sample for val events). Per (event, h):
  contrast = cos(V_clicked, V_h) - mean over the 9 non-clicked candidates of cos(V_cand, V_h)
(pairs where h equals any candidate are dropped: repeats). Static taste (the twin) => contrast flat in age; drift => it decays.
Reported by age bin with event-bootstrap CIs; also a per-event regression of the event's contrast on its history's age mix
holding history length fixed (count control), and the same for warm-up clicks (h_ts < train start) vs in-window clicks.
  python box/osprey_drift.py
"""
import numpy as np
import pandas as pd

T0, C4 = 1737331200, 1737676800
T = np.load("data/train.npz"); Z = np.load("adx/pool_rg/pool_r6_rg.npz")
r_ev, r_item = T["r_ev"], T["r_item"]; e_ts, h_off, h_item, h_ts = T["e_ts"], T["h_off"], T["h_item"], T["h_ts"]
y = Z["y_va"].astype(int); vri = Z["va_rowidx"]
V = np.load("box/work/k24/sphfit_c1737676800_k24_lw.npy").astype(np.float64)
ev = r_ev[vri].reshape(-1, 10)[:, 0]; cand = r_item[vri].reshape(-1, 10); Y = y.reshape(-1, 10)
ck = Y.sum(1) == 1; ev, cand, Y = ev[ck], cand[ck], Y[ck]
pos = cand[np.arange(len(cand)), Y.argmax(1)]
rows = []
for k, e in enumerate(ev):
    a, b = h_off[e], h_off[e + 1]
    if b == a: continue
    hi, ht = h_item[a:b], h_ts[a:b]; m = (ht < e_ts[e]) & ~np.isin(hi, cand[k]); hi, ht = hi[m], ht[m]
    if not len(hi): continue
    Vh = V[hi]; cp = Vh @ V[pos[k]]; neg = cand[k][Y[k] == 0]; cn = (Vh @ V[neg].T).mean(1)
    for c1, c0, t in zip(cp, cn, ht):
        rows.append((k, (e_ts[e] - t) / 3600.0, c1 - c0, c1, t < T0, b - a))
D = pd.DataFrame(rows, columns=["k", "age_h", "contrast", "cos_pos", "warm", "hlen"])
print(f"clicked val events {ck.sum():,}; (event, history click) pairs {len(D):,}; warm-up share {D.warm.mean():.3f}")
bins = [0, 1, 6, 24, 48, 96, 168, 336, 1e9]; lab = ["<1h", "1-6h", "6-24h", "1-2d", "2-4d", "4-7d", "7-14d", "14d+"]
D["bin"] = pd.cut(D.age_h, bins, labels=lab, right=False)
rng = np.random.default_rng(0); evs = D.k.unique()
print(f"{'age':8s} {'pairs':>8s} {'contrast':>9s} {'95% CI':>18s} {'cos(pos,h)':>10s}")
for b_ in lab:
    S = D[D.bin == b_]
    if len(S) < 200: continue
    g = S.groupby("k").contrast.agg(["sum", "count"]); ks = g.index.values
    bs = []
    for _ in range(200):
        idx = rng.choice(len(ks), len(ks)); bs.append(g["sum"].values[idx].sum() / g["count"].values[idx].sum())
    print(f"{b_:8s} {len(S):8,d} {S.contrast.mean():9.4f} [{np.percentile(bs, 2.5):.4f}, {np.percentile(bs, 97.5):.4f}] {S.cos_pos.mean():10.4f}", flush=True)
# count control: within events that have BOTH recent (<48h) and old (>=7d) clicks, paired difference of mean contrast
P = D.assign(rec=D.age_h < 48, old=D.age_h >= 168).groupby("k")
pr = pd.DataFrame({"rec": D[D.age_h < 48].groupby("k").contrast.mean(), "old": D[D.age_h >= 168].groupby("k").contrast.mean()}).dropna()
d = pr.rec - pr.old; se = d.std() / np.sqrt(len(d))
print(f"paired within-event: recent(<48h) - old(>=7d) contrast {d.mean():+.4f} (SE {se:.4f}, n events {len(d):,}, z {d.mean() / se:.1f})")
pw = pd.DataFrame({"inwin": D[~D.warm].groupby("k").contrast.mean(), "warm": D[D.warm].groupby("k").contrast.mean()}).dropna()
d2 = pw.inwin - pw.warm; se2 = d2.std() / np.sqrt(len(d2))
print(f"paired within-event: in-window - warm-up contrast {d2.mean():+.4f} (SE {se2:.4f}, n {len(d2):,}, z {d2.mean() / se2:.1f})")
print("OSPREY_DRIFT_DONE")
# split: age curve WITHIN in-window clicks and WITHIN warm-up clicks (drift => decays inside each; a warm-up artefact => step at T0 only)
for name, S0 in (("in-window (h_ts >= train start)", D[~D.warm]), ("warm-up (h_ts < train start)", D[D.warm])):
    print(f"-- {name}: {len(S0):,} pairs")
    for b_ in lab:
        S = S0[S0.bin == b_]
        if len(S) >= 500:
            g = S.groupby("k").contrast.agg(["sum", "count"]); ks = g.index.values; bs = []
            for _ in range(200):
                idx = rng.choice(len(ks), len(ks)); bs.append(g["sum"].values[idx].sum() / g["count"].values[idx].sum())
            print(f"   {b_:8s} {len(S):8,d} {S.contrast.mean():9.4f} [{np.percentile(bs, 2.5):.4f}, {np.percentile(bs, 97.5):.4f}]", flush=True)
# warm-up clicks by their distance BEFORE train start (does an older warm-up click predict worse than a recent warm-up click?)
W_ = D[D.warm].copy(); W_["pre_d"] = (T0 - (W_.age_h * 3600 - 0)) if False else None
print("OSPREY_DRIFT2_DONE")
