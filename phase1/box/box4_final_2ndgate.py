#!/usr/bin/env python3
"""box4 2nd gate (FIXED g's = box3's medians, no refit) of box3's FINAL ratkoV95 set vs P5 (Marsellus 02:51 / box3 02:59).
Per house half h: B = per-half refit of 14a's members + 0.02 R102 + r95 split + 0.034 W6b (P5's offsets without f24).
  P5_h    = B + 0.07 fm_f24
  FINAL_h = B + 0.07 jb015bu03 + 0.0375 gA5 + 0.0125 t_b14_max − 0.0175 iage×hlen[W] + 0.0125 ilimp×ictr[W] − 0.0125 gA2 iage×hlen[E] − 0.02 slateatt
  gA5 = zs(0.025 tr25×ilclk[W] + 0.0175 tr25×ulev[W] − 0.015 ilastclk²[E] − 0.015 tr25×uhc[E] + 0.005 tb14×hlen[W]) (box1's internal g's).
Report select {0,1} / confirm {2,3} deltas FINAL − P5, 4-half mean, stitched confirm-half bootstrap; and remove-one (each component's g → 0).
"""
import multiprocessing as mp
import os
import sys

os.environ["BASE"] = "P5"; os.environ.setdefault("CAND", "box5_r95clogit")
for k, v in (("ZD", "../box4_r98/c13s"), ("M", "../box4_r98/c13/m"), ("R89", "../box4_r98/r89")):
    os.environ.setdefault(k, v)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
from sklearn.metrics import roc_auc_score

import box4_r98b_offsets as H

y, HV, D = H.y, H.HALVES, "../box4_r98/gF"
L = lambda f: H.load_col(f"{D}/{f}") if not f.startswith("..") else H.load_col(f)
zs = lambda v: (v - v.mean()) / v.std()
g5 = zs(0.025 * L("box1_gA_taste_r25_x_i_lclk_W_va.npy") + 0.0175 * L("box1_gA_taste_r25_x_u_lev_W_va.npy") - 0.015 * L("box1_gA_i_lastclk_x_i_lastclk_E_va.npy")
        - 0.015 * L("box1_gA_taste_r25_x_u_hc_E_va.npy") + 0.005 * L("box1_gA_taste_b14_x_h_len_W_va.npy"))
COMP = {"swap_jb015": (0.07, L("magpie_f24jb015bu03_va.npy")), "gA5": (0.0375, g5), "t_b14_max": (0.0125, L("box2_gE_tb14max_va.npy")),
        "iage_hlen_W": (-0.0175, L("box1_gA_i_age_x_h_len_W_va.npy")), "ilimp_ictr_W": (0.0125, L("box1_gA_i_limp_x_i_ctr_W_va.npy")),
        "gA2_iage_hlen_E": (-0.0125, L("box1_gA2_T3_i_age_x_h_len_E_va.npy")), "slateatt": (-0.02, L("../box4_r98/vin/vincent_slateatt_va.npy"))}
if os.environ.get("EXTRA"):   # EXTRA=tag:file:g (file in gF dir), added to the FINAL set
    for x in os.environ["EXTRA"].split(","):
        t, f, g = x.split(":"); COMP[t] = (float(g.rstrip("z")), zs(L(f)) if g.endswith("z") else L(f))   # g suffix z = z-score the file
for t in [x for x in os.environ.get("DROP", "").split(",") if x]:   # DROP=tag,tag removes components from the set
    COMP.pop(t)
F24 = H.F24


def score(B, drop=None):
    return B + sum(g * c for k, (g, c) in COMP.items() if k != drop) + (0.07 * F24 if drop == "swap_jb015" else 0.0)


if __name__ == "__main__" and not os.environ.get("ADDC"):
    with mp.get_context("fork").Pool(4) as P:
        BB = [b - 0.07 * F24 for b in P.map(H.half_base, [(h, None) for h in range(4)])]
    p5 = [roc_auc_score(y[~HV[h]], (BB[h] + 0.07 * F24)[~HV[h]]) for h in range(4)]
    for drop in [None] + list(COMP):
        d = []; sb = np.zeros(len(y)); sc = np.zeros(len(y))
        for h in range(4):
            te = ~HV[h]; s = score(BB[h], drop); d.append(roc_auc_score(y[te], s[te]) - p5[h])
            if h >= 2:
                sb[te] = (BB[h] + 0.07 * F24)[te]; sc[te] = s[te]
        d = np.array(d)
        if drop is None:
            bt = H.wauc_boot(sc) - H.wauc_boot(sb)
            print(f"FINAL (fixed g) vs P5: select {np.round(d[:2] * 1e5, 1)} confirm {np.round(d[2:] * 1e5, 1)}e-5  4-half mean {d.mean():+.6f}  confirm mean {d[2:].mean():+.6f}  "
                  f"stitched-confirm P {(bt > 0).mean():.3f} p10 {np.percentile(bt, 10):+.6f}", flush=True)
            full = d.mean()
        else:
            print(f"  remove {drop:16s}: 4-half mean {d.mean():+.6f}  (component's marginal {full - d.mean():+.6f})", flush=True)


def add_gate(cand_path, grid=np.r_[-0.05, -0.04, -0.03, -0.025, -0.02, -0.015, -0.01, -0.005, 0.0, 0.005, 0.01, 0.02, 0.03]):
    """ADD one column on the fixed set: g picked per train half, test-half delta, stitched confirm-half bootstrap."""
    c = L(cand_path)
    with mp.get_context("fork").Pool(4) as P:
        BB = [b - 0.07 * F24 for b in P.map(H.half_base, [(h, None) for h in range(4)])]
    d, gs = [], []; sb = np.zeros(len(y)); sc = np.zeros(len(y))
    for h in range(4):
        tr, te = HV[h], ~HV[h]; s0 = score(BB[h])
        g = grid[int(np.argmax([roc_auc_score(y[tr], s0[tr] + g * c[tr]) for g in grid]))]; s1 = s0 + g * c
        d.append(roc_auc_score(y[te], s1[te]) - roc_auc_score(y[te], s0[te])); gs.append(g)
        if h >= 2:
            sb[te] = s0[te]; sc[te] = s1[te]
    d = np.array(d); bt = H.wauc_boot(sc) - H.wauc_boot(sb); Pp = (bt > 0).mean()
    print(f"ADD {os.path.basename(cand_path)} on set {sorted(COMP)}: select {np.round(d[:2] * 1e5, 1)} confirm {np.round(d[2:] * 1e5, 1)}e-5  "
          f"4-half {d.mean():+.6f}  g {gs}  confirm-boot P {Pp:.3f} p10 {np.percentile(bt, 10):+.6f}  -> "
          f"{'PASS' if d[2] > 0 and d[3] > 0 and Pp >= 0.85 else 'fail'}", flush=True)


if __name__ == "__main__" and os.environ.get("ADDC"):
    add_gate(os.environ["ADDC"])
