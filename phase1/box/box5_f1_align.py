#!/usr/bin/env python3
"""Zed audit F1 (box5, Marsellus 19:03): ALIGNMENT, label-free. For every ev column in the counted B+L22 (+C2) chain, the mean
within-event Pearson corr with P5's own score on EVAL (pool ev_rowid order = the CSV's) vs the same on VAL (pool va order).
Each column is read in the order the chain CONSUMES it (declared per column); the other order is printed as a diagnostic
(a correctly aligned column has a near-0 within-event corr in the wrong order). FLAG if eval corr < 0.5 x val corr.
"""
import json, sys
import numpy as np, pandas as pd

sys.argv = ["gate.py", "show"]
import importlib.util
spec = importlib.util.spec_from_file_location("G", "box/gate.py"); G = importlib.util.module_from_spec(spec); spec.loader.exec_module(G)
Z = np.load("adx/pool_rg/pool_r6_rg.npz"); erid = Z["ev_rowid"]; N_ev = len(erid)
E = np.load("data/eval.npz"); rid = E["r_rowid"]; pos = pd.Series(np.arange(len(rid)), index=rid); e2p = pos.loc[erid].values   # eval-order idx for each pool row
ev_of_ev = E["r_ev"][e2p]; ev_of_va = G.ev_of
p5csv = pd.read_csv("../box5_dl/pchk/box2_PROBE_P5.csv").set_index("rowid")["predicted_probability"]
P5e = p5csv.loc[erid.astype(p5csv.index.dtype)].values.astype(float); P5v = np.load("../box5_dl/c13s/box2_PROBE_P5_va.npy").astype(float).ravel()

def wcorr(a, b, ev):   # mean within-event Pearson corr
    o = np.argsort(ev, kind="stable"); a, b, ev = a[o], b[o], ev[o]; _, st = np.unique(ev, return_index=True)
    n = np.diff(np.append(st, len(ev))); keep = n >= 2
    am = np.add.reduceat(a, st) / n; bm = np.add.reduceat(b, st) / n; ra = a - np.repeat(am, n); rb = b - np.repeat(bm, n)
    cab = np.add.reduceat(ra * rb, st); caa = np.add.reduceat(ra * ra, st); cbb = np.add.reduceat(rb * rb, st)
    ok = keep & (caa > 0) & (cbb > 0); return float(np.mean(cab[ok] / np.sqrt(caa[ok] * cbb[ok]))), float(ok.mean())

cols = []   # (name, va (pool order), ev raw, declared order 'pool' | 'eval')
for k in G.W:
    cols.append((f"pool:{k}", Z[f"va_{k}"].astype(float), Z[f"ev_{k}"].astype(float), "pool"))
K = json.load(open("box/final/kept_combo14a_local.json")); G.kept = K
for f in K:
    va = G.load_va(f["val"], f["val_rows"]); r = np.load(f["ev_rows"]); ridk = rid[r]
    evs = [np.load(p).astype(float).ravel() for p in f["ev"].split(",")]; ev_pool = np.mean([pd.Series(v, index=ridk).loc[erid].values for v in evs], 0)
    cols.append((f"kept:{f['name']}", va, ev_pool, "pool"))
    if np.array_equal(r, np.arange(len(rid))): cols[-1] = cols[-1][:3] + ("pool",)
A2 = "box/work/box3/repro/c14a/z/a2parts"
cols += [("R a1terms", np.load(f"{A2}/a1terms_va.npy"), np.load(f"{A2}/a1terms_ev.npy"), "pool"), ("J j14cen", np.load(f"{A2}/j14cen_va.npy"), np.load(f"{A2}/j14cen_ev.npy"), "pool")]
M = {x["part"] + "|" + x["leg"]: x["local_path"] for x in json.load(open("box/final/MANIFEST_P5_inputs.json"))["inputs"]}
for part in ("f24", "r102", "r95off", "w6b", "P5 off"):
    va = [v for k, v in M.items() if k.startswith(part + "|") and k.endswith("|va")]; ev = [v for k, v in M.items() if k.startswith(part + "|") and k.endswith("|ev")]
    if va and ev: cols.append((f"OFF:{part}", np.load(va[0]), np.load(ev[0]), "eval"))
D = "../box5_dl/"
for name, va, ev in (("P11c:L1", D + "d6/box4_L1_va.npy", D + "d6/box4_L1_ev.npy"), ("P11c:cdm", D + "p78/jules_cdm_va.npy", D + "p78/jules_cdm_ev.npy"),
                     ("P11c:anti10", D + "p78/box1c_anti10_add_va.npy", D + "p78/box1c_anti10_add_ev.npy"), ("P11c:limpctrW", D + "p78/box1c_gA_i_limp_x_i_ctr_W_va.npy", D + "p78/box1c_gA_i_limp_x_i_ctr_W_ev.npy"),
                     ("P10:J6", D + "r187/box1_j6n16_va.npy" if __import__("os").path.exists(D + "r187/box1_j6n16_va.npy") else D + "p10/box1_j6n16_va.npy", D + "p10/box1_j6n16_ev.npy")):
    cols.append((name, np.load(va), np.load(ev), "eval"))
cols += [("L22B30", np.load(D + "l22/x/data/r8/d6/lev2_L22B30_va.npy"), np.load(D + "l22/x/data/r8/d6/lev2_L22B30_ev.npy"), "pool"),
         ("C2 carry", None, np.load(D + "srs5/x/data/fable5_carry_ev_poolorder.npy"), "pool")]
flags = []
print(f"{'column':34s} {'order':5s} {'val wcorr':>9s} {'ev wcorr':>9s} {'ratio':>6s} | ev wcorr if read in the OTHER order", flush=True)
for name, va, ev, order in cols:
    ev = np.asarray(ev, float).ravel(); assert len(ev) == N_ev, (name, len(ev))
    ev_dec = ev[e2p] if order == "eval" else ev; ev_alt = ev if order == "eval" else ev[e2p]
    cv = wcorr(np.asarray(va, float).ravel(), P5v, ev_of_va)[0] if va is not None else float("nan")
    ce, fr = wcorr(ev_dec, P5e, ev_of_ev); ca, _ = wcorr(ev_alt, P5e, ev_of_ev)
    ratio = ce / cv if va is not None and abs(cv) > 1e-9 else float("nan"); fl = (va is not None and abs(cv) > 0.02 and (ratio < 0.5)) or (va is None and abs(ce) < 0.5 * abs(ca))
    if fl: flags.append(name)
    print(f"{name:34s} {order:5s} {cv:+9.4f} {ce:+9.4f} {ratio:6.2f} | {ca:+.4f}{'   <-- FLAG' if fl else ''}  (events with variation {fr:.3f})", flush=True)
print(f"F1 FLAGS: {flags if flags else 'none'}", flush=True)
