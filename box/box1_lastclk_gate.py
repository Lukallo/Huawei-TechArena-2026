#!/usr/bin/env python3
"""box1: gA5comp's i_lastclk^2 [E] part drifts on eval (item last clicks frozen at C7 -> recency grows with eval day: ev per-day mean of the
part -0.02 .. +2.48 sd on days 0..6). SWAP gate on B176 + clean gA5 + clean anti10: gA5 variants (a) LASTCLK=cut (recency at the cut),
(b) i_lastclk part dropped, (c) part per-day demeaned (va: by val day). g per train half, house halves, confirm boot; per-day eval drift shown."""
import numpy as np
from sklearn.metrics import roc_auc_score as A
L = lambda p: np.load(p).astype(float).ravel(); zs = lambda x: (x - x.mean()) / x.std()
Z = np.load("adx/pool_rg/pool_r6_rg.npz"); y = Z["y_va"].astype(int); E = len(y) // 10
T = np.load("data/train.npz"); Ev = np.load("data/eval.npz"); C4, C7 = 1737676800, 1737936000
dva = (T["e_ts"][T["r_ev"][Z["va_rowidx"]]] - C4) // 86400; dev = (Ev["e_ts"][Ev["r_ev"]] - C7) // 86400
GG = {"taste_r25_x_i_lclk_W": 0.025, "taste_r25_x_u_lev_W": 0.0175, "i_lastclk_x_i_lastclk_E": -0.015, "taste_r25_x_u_hc_E": -0.015, "taste_b14_x_h_len_W": 0.005}
def comp(d, sd, drop=False, dm=False):
    out = 0
    for k, g in GG.items():
        c = L(f"{d}/box1c_gA_{k}_{sd}.npy")
        if k.startswith("i_lastclk"):
            if drop: continue
            if dm:
                dd = dva if sd == "va" else dev
                for x in np.unique(dd): c[dd == x] -= c[dd == x].mean()
        out = out + g * c
    return out
gold = zs(sum(g * L(f"box/work/gridA/up/box1_gA_{k}_va.npy") for k, g in GG.items()))
gn = zs(comp("box/work/gAclean", "va")); an = L("box/work/gAclean/box1c_anti10_add_va.npy")
B0 = L("box/work/combo13/box3_B176_va.npy") - 0.0275 * gold + 0.0175 * an         # gA5 removed
V = {"clean (current)": gn, "lastclk@cut": zs(comp("box/work/gAclean_lc", "va")), "lastclk dropped": zs(comp("box/work/gAclean", "va", drop=True)), "lastclk day-demeaned": zs(comp("box/work/gAclean", "va", dm=True))}
EVV = {"clean (current)": comp("box/work/gAclean", "ev"), "lastclk@cut": comp("box/work/gAclean_lc", "ev"), "lastclk dropped": comp("box/work/gAclean", "ev", drop=True), "lastclk day-demeaned": comp("box/work/gAclean", "ev", dm=True)}
rng = np.random.default_rng(0); H = [np.repeat(rng.random(E) < 0.5, 10) for _ in range(2)]
g_ = np.random.default_rng(1); Wb = [np.repeat(np.bincount(g_.integers(0, E, E), minlength=E).astype(float), 10) for _ in range(300)]
def wauc(sc, w):
    o_ = np.argsort(sc, kind="mergesort"); _, inv = np.unique(sc[o_], return_inverse=True)
    wp = np.bincount(inv, w[o_] * y[o_]); wn = np.bincount(inv, w[o_] * (1 - y[o_])); cn = np.cumsum(wn) - wn
    return float(((cn + 0.5 * wn) * wp).sum() / (wp.sum() * wn.sum()))
G = np.round(np.arange(0.0, 0.0701, 0.0025), 4); ref = B0 + 0.0375 * gn
for nm, c in V.items():
    out = []
    for rp in range(2):
        for s in (0, 1):
            tr = H[rp] if s == 0 else ~H[rp]; g = max(G, key=lambda gg: A(y[tr], B0[tr] + gg * c[tr])); out.append((g, A(y[~tr], B0[~tr] + g * c[~tr]) - A(y[~tr], B0[~tr])))
    st = B0.copy(); st[~H[1]] = (B0 + out[2][0] * c)[~H[1]]; st[H[1]] = (B0 + out[3][0] * c)[H[1]]
    ds = np.array([wauc(st, w) - wauc(ref, w) for w in Wb])
    e = EVV[nm]; m, sdv = (c * 0 + V[nm]).mean(), 1.0
    va_raw = comp("box/work/gAclean_lc" if nm == "lastclk@cut" else "box/work/gAclean", "va", drop=nm == "lastclk dropped", dm=nm == "lastclk day-demeaned")
    ze = (e - va_raw.mean()) / va_raw.std()
    print(f"{nm:22s} g {[float(o[0]) for o in out]} gain vs no-gA5 d {np.round([o[1] * 1e5 for o in out], 1)}e-5 con {np.mean([o[1] for o in out[2:]]):+.6f} | vs current gA5 (confirm-stitched) {np.mean(ds):+.6f} P>cur {(ds > 0).mean():.2f} | ev per-day mean {[round(float(ze[dev == d].mean()), 2) for d in range(7)]}", flush=True)
