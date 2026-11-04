#!/usr/bin/env python3
"""box1 R153 TASTE-ESTIMATOR swap (osprey R136 oracle: gA5 true-vs-estimated row AUC .83 vs .75 -> the user-taste estimate is the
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
for b in (0.2, 0.5, 1.0):
    TV[f"neg_{b:g}"] = (unit(roc(neg=b))[u] * V[i]).sum(1)
for tau in (1.0, 3.0, 10.0):
    TV[f"dec_{tau:g}"] = (unit(roc(w=np.exp(-(C4 - ct) / (tau * 86400.0))))[u] * V[i]).sum(1)
TV["idf"] = (unit(roc(w=1.0 / np.log(2 + clk[ci])))[u] * V[i]).sum(1)
n_u = np.maximum(np.bincount(cu, minlength=NU), 1)[:, None]; M = roc() / n_u
TV["conc"] = (M[u] * V[i]).sum(1)
# lse over the user's clicked items (dedup per user), chunked
o = np.argsort(cu, kind="stable"); cuo, cio = cu[o], ci[o]
key = np.unique(cuo.astype(np.int64) * GA.NI + cio); du, di = key // GA.NI, key % GA.NI
st = np.searchsorted(du, np.arange(NU)); en = np.searchsorted(du, np.arange(NU), side="right")
for k in (3.0, 8.0):
    out = np.zeros(len(u))
    for a in range(0, len(u), 20000):
        uu, ii = u[a:a + 20000], i[a:a + 20000]; ln = en[uu] - st[uu]
        rr = np.repeat(np.arange(len(uu)), ln); idx = np.repeat(st[uu], ln) + (np.arange(ln.sum()) - np.repeat(np.cumsum(ln) - ln, ln))
        c = (V[ii[rr]] * V[di[idx]]).sum(1); mx = np.full(len(uu), -50.0); np.maximum.at(mx, rr, k * c)
        s = np.bincount(rr, weights=np.exp(k * c - mx[rr]), minlength=len(uu)); res = (mx + np.log(np.maximum(s, 1e-300) / np.maximum(ln, 1))) / k
        out[a:a + 20000] = np.where(ln > 0, res, 0.0)
    TV[f"lse_{k:g}"] = out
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
if __name__ == "__main__":
    with Pool(len(TV)) as p: res = p.map(ev, list(TV))
    for t, out in res:
        sw = [o[1] for o in out]; ad = [o[3] for o in out]
        print(f"{t:8s} SWAP g {[o[0] for o in out]} d {np.round(np.array(sw) * 1e5, 1)}e-5 sel {np.mean(sw[:2]):+.6f} con {np.mean(sw[2:]):+.6f} | ADD g {[round(o[2], 4) for o in out]} d {np.round(np.array(ad) * 1e5, 1)}e-5 con {np.mean(ad[2:]):+.6f}", flush=True)
        np.save(f"box/work/gridA/r153_{t}_gA5_va.npy", zs(comp(t)).astype(np.float32))
