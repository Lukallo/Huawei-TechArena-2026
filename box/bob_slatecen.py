#!/usr/bin/env python3
"""Bond lane (5), bob (pre-registered 17:2x UTC 4 Nov): SLATE-CENTROID USER PROXY columns, to be gated as ADDs on P5 (box3_add_gate.py, 5 legs).
For every scored row j in event e (10 rows): c_j = cos(V[item_j], mean_{k != j} V[item_k])  (leave-one-out slate centroid, joint-b14 V, unit rows);
  column A  bob_slatecen     = c_j demeaned within the event (within-slate signal only; the between-event part is a slate property, not a user one)
  column B  bob_slatecen_cold = column A on rows whose user has h_len <= 2 at the cut (hlen = diff(h_off) of the event), 0 elsewhere
  record    slate coherence  = mean pairwise cos of the 10 items (per event), printed as a quantile table + AUC of A within cold / warm.
Three sides: va = pool va_rowidx (p5in_adx__pool_rg__pool_r6_rg.npz), d6 = box5_d6_rows (dec258b6), ev = pool ev_rowid (eval rows).
No labels are used; the only input beyond the slate is V (a fit at the matching cut: C4 for va, C6 for d6, C7 for ev — pass VFILE_* per side).
  VFILE_VA=... VFILE_D6=... VFILE_EV=... POOL=<pool_r6_rg.npz> D6ROWS=box/work/r170/box5_d6_rows.npy OUT=box/work/bob python box/bob_slatecen.py
"""
import hashlib, os
import numpy as np
md5 = lambda p: hashlib.md5(open(p, "rb").read()).hexdigest()[:8]
OUT = os.environ.get("OUT", "box/work/bob"); os.makedirs(OUT, exist_ok=True)
T = np.load("data/train.npz"); E = np.load("data/eval.npz"); P = np.load(os.environ["POOL"])
def side(name, Z, rows, vfile):
    V = np.load(vfile).astype(np.float64); V /= np.maximum(np.linalg.norm(V, axis=1, keepdims=True), 1e-12)
    rows = np.asarray(rows, np.int64); assert len(rows) % 10 == 0
    it = Z["r_item"][rows].astype(np.int64).reshape(-1, 10); ev = Z["r_ev"][rows].reshape(-1, 10); assert (ev == ev[:, :1]).all(), "rows are not 10-row events"
    X = V[it]                                   # (E, 10, d)
    S = X.sum(1, keepdims=True); loo = (S - X) / 9.0; loo /= np.maximum(np.linalg.norm(loo, axis=2, keepdims=True), 1e-12)
    c = (X * loo).sum(2)                        # (E, 10) leave-one-out cosine
    A = c - c.mean(1, keepdims=True)
    hl = np.diff(Z["h_off"])[ev[:, 0]]; cold = hl <= 2
    B = np.where(cold[:, None], A, 0.0)
    G = X @ X.transpose(0, 2, 1); coh = (G.sum((1, 2)) - np.einsum("eii->e", G)) / 90.0
    print(f"{name}: events {len(ev)} cold(h_len<=2) {cold.mean():.3f}; coherence quantiles {np.quantile(coh, [0.1, 0.5, 0.9]).round(3).tolist()}; A sd {A.std():.4f}", flush=True)
    if "r_click" in Z.files and name != "ev":
        from sklearn.metrics import roc_auc_score as AUC
        y = Z["r_click"][rows].astype(int).reshape(-1, 10)
        for tag, m in (("all", np.ones(len(ev), bool)), ("cold", cold), ("warm", ~cold)):
            print(f"  {name} AUC of A {tag}: {AUC(y[m].ravel(), A[m].ravel()):.5f}  (raw c {AUC(y[m].ravel(), c[m].ravel()):.5f})", flush=True)
    for tag, col in (("bob_slatecen", A), ("bob_slatecen_cold", B)):
        p = f"{OUT}/{tag}_{name}.npy"; np.save(p, col.ravel().astype(np.float32)); print(f"  wrote {p} {md5(p)}", flush=True)
side("va", T, P["va_rowidx"], os.environ["VFILE_VA"])
if os.environ.get("VFILE_D6"): side("d6", T, np.load(os.environ["D6ROWS"]), os.environ["VFILE_D6"])
if os.environ.get("VFILE_EV"): side("ev", E, P["ev_rowid"], os.environ["VFILE_EV"])
