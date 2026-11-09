#!/usr/bin/env python3
"""box4 M2 MR-LIFT (pre-registered d5ba2709): multi-resolution, partition-bagged user-taste-segment x item-taste-group lift.
Per cut c: signed-ALS fit(c) (magpie mg_l1_sals.py @089c3b0, the G6 settings K16 A0.3 LAM3 WS0.1 SW20 svd) -> P (users), Q (items);
user segments = MiniBatchKMeans(K_u) on unit P (users with |P| > 0), item groups = MiniBatchKMeans(K_i) on unit Q,
K_u in {10, 20, 50}, K_i in {32, 128, 512}, seeds 0-6; counts from LABELLED train rows with e_ts < c only;
lift = log(((clk_sg + 20 ctr_g) / (imp_sg + 20)) / ctr_g), ctr_g = (clk_g + 20 ctr) / (imp_g + 20); users without a vector -> 0.
Column = mean of the 63 lifts.
  MODE=val|d6|ev python box/box4_mrlift.py  -> box/work/mrlift/mrlift_{mode}.npy in the k24 v_Rva / d6_Rva / final_Rev row order
"""
import os, subprocess, time
import numpy as np
from sklearn.cluster import MiniBatchKMeans

t0 = time.time(); log = lambda *a: print(f"[{time.time() - t0:6.0f}s]", *a, flush=True)
MODE = os.environ["MODE"]; DAY, T0 = 86400, 1737331200
CUT = {"val": T0 + 4 * DAY, "d6": T0 + 6 * DAY, "ev": T0 + 7 * DAY}[MODE]
for k_, v_ in dict(K="16", A="0.3", LAM="3", WS="0.1", SW="20", INIT="svd", POOL="adx/pool_rg/pool_r6_rg.npz", MODE="raw").items():
    os.environ[k_] = v_   # mg_l1_sals reads MODE too: keep it at its default 'raw' inside the exec
src = subprocess.run(["git", "show", "089c3b0:mg_l1_sals.py"], capture_output=True, text=True, check=True).stdout
g = {"__name__": "mg_l1"}; exec(src.split("def event_features")[0], g)
F = g["fit"](CUT); P = F["P"].astype(np.float64); Q = F["Q"].astype(np.float64); log(f"ALS fit at {CUT}: P {P.shape} Q {Q.shape}")
T = np.load("data/train.npz"); r_ts = T["e_ts"][T["r_ev"]]; lab = r_ts < CUT
lu, li, lc = T["r_user"][lab].astype(np.int64), T["r_item"][lab].astype(np.int64), T["r_click"][lab].astype(np.float64)
ctr = lc.mean(); log(f"labelled rows < cut: {lab.sum():,}, ctr {ctr:.4f}")
if MODE == "ev":
    E = np.load("data/eval.npz"); rows = np.load("box/work/k24/final_Rev.npy"); tu, ti = E["r_user"][rows].astype(np.int64), E["r_item"][rows].astype(np.int64)
else:
    rows = np.load("box/work/k24/v_Rva.npy" if MODE == "val" else "box/work/k24/d6_Rva.npy"); tu, ti = T["r_user"][rows].astype(np.int64), T["r_item"][rows].astype(np.int64)
    assert (r_ts[rows] >= CUT).all(), "a scored row lies before the cut"
nP = np.linalg.norm(P, axis=1); hasP = nP > 0; Pu = P[hasP] / nP[hasP, None]
Qn = Q / (np.linalg.norm(Q, axis=1, keepdims=True) + 1e-9)
acc = np.zeros(len(rows)); n = 0
for s in range(7):
    useg = {}
    for Ku in (10, 20, 50):
        lab_u = np.full(len(P), -1); lab_u[hasP] = MiniBatchKMeans(Ku, n_init=3, random_state=s, batch_size=8192).fit(Pu).predict(Pu); useg[Ku] = lab_u
    for Ki in (32, 128, 512):
        grp = MiniBatchKMeans(Ki, n_init=3, random_state=s, batch_size=8192).fit(Qn).predict(Qn)
        gi = grp[li]; imp_g = np.bincount(gi, minlength=Ki); clk_g = np.bincount(gi, weights=lc, minlength=Ki); ctr_g = (clk_g + 20 * ctr) / (imp_g + 20)
        for Ku, lab_u in useg.items():
            su = lab_u[lu]; ok = su >= 0; cell = su[ok] * Ki + gi[ok]
            imp = np.bincount(cell, minlength=Ku * Ki); clk = np.bincount(cell, weights=lc[ok], minlength=Ku * Ki)
            cg = np.tile(ctr_g, Ku); lift = np.log(((clk + 20 * cg) / (imp + 20)) / cg)
            tsu = lab_u[tu]; tg = grp[ti]; col = np.where(tsu >= 0, lift[np.maximum(tsu, 0) * Ki + tg], 0.0)
            acc += col; n += 1
    log(f"  seed {s} done ({n} cells)")
out = acc / n; os.makedirs("box/work/mrlift", exist_ok=True); np.save(f"box/work/mrlift/mrlift_{MODE}.npy", out)
log(f"MRLIFT_OK {MODE}: {len(out):,} rows, mean {out.mean():+.4f} sd {out.std():.4f}, share of rows with a user vector {np.mean(hasP[tu]):.3f}")
