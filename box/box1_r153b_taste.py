#!/usr/bin/env python3
"""box1 R153b (hist / slate / anti-decay / pre-T0 variants + ADD bootstrap) TASTE-ESTIMATOR swap (osprey R136 oracle: gA5 true-vs-estimated row AUC .83 vs .75 -> the user-taste estimate is the
lever). Rebuild gA5's three taste_r25 columns (x i_lclk W, x u_lev W, x u_hc E; same GRID A construction / residualisation, same
internal g's) from alternative USER-taste estimates over the same R25 c4 item vectors, all label-free and < C4:
  r25    baseline Rocchio (unit mean of clicked items)                       -> must reproduce B176's gA5
  neg_b  Rocchio with negative feedback: unit(mean clicked - b * mean skipped (non-clicked impressions < C4))
  dec_t  recency-weighted Rocchio, weight exp(-(C4 - t) / tau days)
  idf    clicks weighted 1 / log(2 + item clicks < C4)
  conc   cos * |mean clicked| (taste concentration: diffuse users shrink)
  lse_k  per-row log-mean-exp(k * cos(item, each clicked item)) / k  (multimodal taste)
SWAP on B176: s = B176 - 0.0275 * std(gA5) + g * std(gA5_variant); g per train half (house halves rng(0), 2 reps x 2), test delta;
also ADD (keep gA5, add the variant composite residualised on gA5). Reports 4-half deltas; select {0,1} / confirm {2,3}.
  python box/box1_r153_taste.py
"""
import sys, numpy as np
sys.path.insert(0, "box"); sys.argv = ["x"]
import box1_gridA as GA
from sklearn.metrics import roc_auc_score
from multiprocessing import Pool
C4 = GA.C4; unit = GA.unit; zs = GA.zs; T = GA.T
V = unit(np.load("box/work/r25/sphfit_c1737676800_k24_r25gb1.npy").astype(np.float64))
u, i = GA.u, GA.i; NU = GA.NU; cu, ci, ct = GA.cu, GA.ci, GA.ct
r_u, r_i, r_c, rt = GA.r_u, GA.r_i, GA.r_c, GA.rt
sk = (rt < C4) & (r_c == 0); su, si = r_u[sk], r_i[sk]
clk = np.bincount(r_i[(rt < C4) & (r_c == 1)], minlength=GA.NI).astype(float)
def roc(w=None, neg=0.0):
    S = np.zeros((NU, 8)); np.add.at(S, cu, V[ci] * (1.0 if w is None else w[:, None]))
    if neg:
        n = np.maximum(np.bincount(cu, weights=None if w is None else w, minlength=NU), 1e-9)[:, None]
        Sn = np.zeros((NU, 8)); np.add.at(Sn, su, V[si]); m = np.maximum(np.bincount(su, minlength=NU), 1)[:, None]
        S = S / n - neg * Sn / m
    return S
TV = {}
TV["r25"] = (unit(roc())[u] * V[i]).sum(1)
nh = int(GA.hk.sum()); ish = np.zeros(len(cu), bool); ish[:nh] = True   # cu = r_[hist < C4, slate clicks < C4]
TV["hist"] = (unit(roc(w=ish.astype(float) + 1e-9))[u] * V[i]).sum(1)
TV["slate"] = (unit(roc(w=(~ish).astype(float) + 1e-9))[u] * V[i]).sum(1)
for tau in (3.0, 10.0):
    TV[f"anti_{tau:g}"] = (unit(roc(w=np.exp(np.minimum((C4 - ct) / (tau * 86400.0), 30))))[u] * V[i]).sum(1)
    TV[f"dec_{tau:g}"] = (unit(roc(w=np.exp(-(C4 - ct) / (tau * 86400.0))))[u] * V[i]).sum(1)
TV["pre_t0"] = (unit(roc(w=(ct < 1737331200).astype(float) + 1e-9))[u] * V[i]).sum(1)
print({k: round(float(np.corrcoef(v, TV['r25'])[0, 1]), 3) for k, v in TV.items()}, flush=True)
STK = [("i_lclk", "W", 0.025), ("u_lev", "W", 0.0175), ("u_hc", "E", -0.015)]
fixed = 0.025 * 0 + (-0.015) * GA.column("i_lastclk", "i_lastclk", "E") + 0.005 * GA.column("taste_b14", "h_len", "W")
def comp(tname):
    GA.Fz["_t"] = zs(TV[tname]); return fixed + sum(g * GA.column("_t", b, arm) for b, arm, g in STK)
B = np.load("box/work/combo13/box3_B176_va.npy").ravel().astype(float); y = GA.y; E = GA.E; H = GA.halves
gA0 = comp("r25"); gs0 = zs(gA0)
try:
    ref = sum(g * np.load(f"box/work/gA/box1_gA_{c}_va.npy").astype(float).ravel() for c, g in {"taste_r25_x_i_lclk_W": 0.025, "taste_r25_x_u_lev_W": 0.0175, "i_lastclk_x_i_lastclk_E": -0.015, "taste_r25_x_u_hc_E": -0.015, "taste_b14_x_h_len_W": 0.005}.items())
    print(f"baseline gA5 corr with box3's gAcomp {np.corrcoef(gA0, ref)[0, 1]:.6f}", flush=True)
except FileNotFoundError: print("no box/work/gA ref", flush=True)
Bm = B - 0.0275 * gs0
G = np.round(np.arange(-0.01, 0.0701, 0.0025), 4)
def ev(tname):
    c = zs(comp(tname)); r = c - np.dot(c, gs0) / np.dot(gs0, gs0) * gs0; r = zs(r); out = []
    for rp in range(2):
        for side in (0, 1):
            tr = H[rp] if side == 0 else ~H[rp]; te = ~tr; b0 = roc_auc_score(y[te], B[te])
            g = max(G, key=lambda gg: roc_auc_score(y[tr], Bm[tr] + gg * c[tr])); sw = roc_auc_score(y[te], Bm[te] + g * c[te]) - b0
            ga = max(np.r_[-0.02:0.0201:0.0025], key=lambda gg: roc_auc_score(y[tr], B[tr] + gg * r[tr])); ad = roc_auc_score(y[te], B[te] + ga * r[te]) - b0
            out.append((g, sw, ga, ad))
    return tname, out
def GA_wauc(sc, w):
    o_ = np.argsort(sc, kind="mergesort"); u_, inv = np.unique(sc[o_], return_inverse=True)
    wp = np.bincount(inv, w[o_] * y[o_]); wn = np.bincount(inv, w[o_] * (1 - y[o_])); cn = np.cumsum(wn) - wn
    return float(((cn + 0.5 * wn) * wp).sum() / (wp.sum() * wn.sum()))
g_ = np.random.default_rng(1); Wb = [np.repeat(np.bincount(g_.integers(0, E, E), minlength=E).astype(float), 10) for _ in range(300)]
if __name__ == "__main__":
    with Pool(len(TV)) as p: res = p.map(ev, list(TV))
    for t, out in res:
        sw = [o[1] for o in out]; ad = [o[3] for o in out]
        print(f"{t:8s} SWAP g {[o[0] for o in out]} d {np.round(np.array(sw) * 1e5, 1)}e-5 sel {np.mean(sw[:2]):+.6f} con {np.mean(sw[2:]):+.6f} | ADD g {[round(o[2], 4) for o in out]} d {np.round(np.array(ad) * 1e5, 1)}e-5 con {np.mean(ad[2:]):+.6f}", flush=True)
        c = zs(comp(t)); r = zs(c - np.dot(c, gs0) / np.dot(gs0, gs0) * gs0); np.save(f"box/work/gridA/r153b_{t}_add_va.npy", r.astype(np.float32))
        st_ = B.copy(); st_[~H[1]] = (B + out[2][2] * r)[~H[1]]; st_[H[1]] = (B + out[3][2] * r)[H[1]]
        ds = np.array([GA_wauc(st_, w) - GA_wauc(B, w) for w in Wb]); print(f"    {t} ADD confirm-halves bootstrap P {(ds > 0).mean():.3f} p10 {np.percentile(ds, 10):+.6f}", flush=True)
