#!/usr/bin/env python3
"""box1 R153e ITEM-VECTOR variants (r16 16-boot bag, multi-recipe cos average) on B176 + 0.0175 anti10; TASTE-ESTIMATOR swap (osprey R136 oracle: gA5 true-vs-estimated row AUC .83 vs .75 -> the user-taste estimate is the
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
import sys, os, numpy as np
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
import glob
def tcos(path):
    Vx = unit(np.load(path).astype(np.float64)); S = np.zeros((NU, Vx.shape[1])); np.add.at(S, cu, Vx[ci]); return (unit(S)[u] * Vx[i]).sum(1)
bs = sorted(glob.glob("box/work/r16/sphfit_c1737676800_k24_r10umix_nc_w1.5_cu0_own_wb0_nd1_boot*.npy"))
cb = [zs(tcos(p)) for p in bs]; TV["r16b1"] = cb[0]; TV["r16bag"] = np.mean(cb, 0); del cb
TV["r16"] = tcos("box/work/r16/sphfit_c1737676800_k24_r10umix_nc_w1.5_cu0_own_wb0_nd1.npy")
ks = ["box/work/r25/sphfit_c1737676800_k24_r25gb1.npy", "box/work/k24/sphfit_c1737676800_k24_lw.npy", "box/work/k20r5/sphfit_c1737676800_k20_lw.npy", "box/work/k16r5/sphfit_c1737676800_k16_lw.npy", "box/work/k14r5/sphfit_c1737676800_k14_lw.npy", "box/work/r18tw/sphfit_c1737676800_k24_r18tw.npy" if os.path.exists("box/work/r18tw/sphfit_c1737676800_k24_r18tw.npy") else "box/work/i2c_r18tw/sphfit_c1737676800_k24_r18tw.npy"]
cc = [zs(tcos(p)) for p in ks]; TV["kavg6"] = np.mean(cc, 0); TV["r25_lw"] = np.mean(cc[:2], 0); TV["k24lw"] = cc[1]; del cc
print({k: round(float(np.corrcoef(v, TV['r25'])[0, 1]), 3) for k, v in TV.items()}, flush=True)
STK = [("i_lclk", "W", 0.025), ("u_lev", "W", 0.0175), ("u_hc", "E", -0.015)]
fixed = 0.025 * 0 + (-0.015) * GA.column("i_lastclk", "i_lastclk", "E") + 0.005 * GA.column("taste_b14", "h_len", "W")
def comp(tname):
    GA.Fz["_t"] = zs(TV[tname]); return fixed + sum(g * GA.column("_t", b, arm) for b, arm, g in STK)
B = np.load("box/work/combo13/box3_B176_va.npy").ravel().astype(float) + 0.0175 * np.load("box/work/gridA/up153/box1_r153anti10_add_va.npy").astype(float); y = GA.y; E = GA.E; H = GA.halves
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
        c = zs(comp(t)); r = zs(c - np.dot(c, gs0) / np.dot(gs0, gs0) * gs0); np.save(f"box/work/gridA/r153e_{t}_add_va.npy", r.astype(np.float32))
        st_ = B.copy(); st_[~H[1]] = (B + out[2][2] * r)[~H[1]]; st_[H[1]] = (B + out[3][2] * r)[H[1]]
        ds = np.array([GA_wauc(st_, w) - GA_wauc(B, w) for w in Wb]); print(f"    {t} ADD confirm-halves bootstrap P {(ds > 0).mean():.3f} p10 {np.percentile(ds, 10):+.6f}", flush=True)
