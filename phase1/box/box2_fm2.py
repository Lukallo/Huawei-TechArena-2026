#!/usr/bin/env python3
"""box2: BOX_JOBS JOB-feinmaster-2. Export the box_r7joint_refit pool, then house-gate A2 (A1 terms R + joint MAP b14 J) over it.

  python box/box2_fm2.py export   # -> OUT/pool_box_r7joint_refit.{npz,json} (+ zip), and a gate dir OUT/g whose pool IS the refit set
  python box/box2_fm2.py cands    # -> candidate val/ev files in OUT/c (S, S+R, S+R+g*J for g in-sample and g=0.105, J) + (c) honest residual
Then box/gate.py runs inside OUT/g (pool = refit set at refit weights, kept = []), so the house rule is applied unchanged.

Refit set = r6_rg pool + box/final/kept_r7joint_refit.json; weights = Caruana 48 on full val (box/refit_write.py's recipe).
Family columns are stored rank-normalised (rank/n), as box/gate.py uses them; gate.py re-ranks, so this is lossless for gating.
S = probit(rank(refit blend)). R = a1terms, J = j14cen (feinmaster's a2parts zip, pool row order, asserted).
"""
import importlib.util
import json
import os
import sys
import zipfile

import numpy as np
import pandas as pd
from scipy.stats import norm, rankdata
from sklearn.metrics import roc_auc_score

OUT = os.environ.get("OUT", "../fm2"); A2 = f"{OUT}/a2parts"; G_DIR = f"{OUT}/g"; C_DIR = f"{OUT}/c"
KEPT_REFIT = "box/final/kept_r7joint_refit.json"; STEPS = 48
cmd = sys.argv[1]


def load_gate():
    sys.argv = ["gate.py", "show"]
    spec = importlib.util.spec_from_file_location("G", "box/gate.py"); G = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(G)
    G.kept = json.load(open(KEPT_REFIT))
    return G


def caruana(X, yy, steps):  # box/refit_write.py's recipe (greedy with replacement on full-val AUC)
    cnt = np.zeros(X.shape[1]); cur = np.zeros(len(X))
    for t in range(steps):
        j = max(range(X.shape[1]), key=lambda j: roc_auc_score(yy, (cur * t + X[:, j]) / (t + 1)))
        cur = (cur * t + X[:, j]) / (t + 1); cnt[j] += 1
    return cnt


def probit_rank(x):
    return norm.ppf(rankdata(x) / (len(x) + 1))


if cmd == "export":
    G = load_gate()
    Sva, Sev = G.pool("va"), G.pool("ev"); names = list(Sva)
    Xva = np.column_stack([Sva[n][0] for n in names]); Xev = np.column_stack([Sev[n][0] for n in names])
    cnt = caruana(Xva, G.y, STEPS)
    w = {n: int(c) for n, c in zip(names, cnt) if c}
    bva, bev = Xva @ cnt / cnt.sum(), Xev @ cnt / cnt.sum()
    print(f"refit weights (/{STEPS}): {w}; in-sample val {roc_auc_score(G.y, bva):.5f}")
    if os.path.exists("box_r7joint_refit.csv"):
        sub = pd.read_csv("box_r7joint_refit.csv").set_index("rowid")["predicted_probability"]
        shipped = sub.loc[G.erid].values
        print(f"eval rank corr vs box_r7joint_refit.csv: {np.corrcoef(rankdata(bev), rankdata(shipped))[0, 1]:.8f}")
    os.makedirs(f"{G_DIR}/adx/pool_rg", exist_ok=True); os.makedirs(f"{G_DIR}/box", exist_ok=True)
    Z = dict(y_va=G.y, va_rowidx=G.vri, ev_rowid=G.erid)
    for j, n in enumerate(names):
        Z[f"va_{n}"] = Xva[:, j].astype(np.float64); Z[f"ev_{n}"] = Xev[:, j].astype(np.float64)
    np.savez(f"{OUT}/pool_box_r7joint_refit.npz", **Z)
    json.dump({"weights": w, "steps": STEPS, "kept": KEPT_REFIT, "note": "va_/ev_ columns are rank/n per family"},
              open(f"{OUT}/pool_box_r7joint_refit.json", "w"), indent=1)
    with zipfile.ZipFile(f"{OUT}/pool_box_r7joint_refit.zip", "w", zipfile.ZIP_DEFLATED) as zf:
        zf.write(f"{OUT}/pool_box_r7joint_refit.npz", "pool_box_r7joint_refit.npz")
        zf.write(f"{OUT}/pool_box_r7joint_refit.json", "pool_box_r7joint_refit.json")
    # gate dir: its "pool" is the refit set (only the families with refit weight > 0), kept = []
    Zg = dict(y_va=G.y, va_rowidx=G.vri, ev_rowid=G.erid)
    for n in w:
        Zg[f"va_{n}"] = Z[f"va_{n}"]; Zg[f"ev_{n}"] = Z[f"ev_{n}"]
    np.savez(f"{G_DIR}/adx/pool_rg/pool_r6_rg.npz", **Zg)
    json.dump({"weights": w}, open(f"{G_DIR}/adx/pool_rg/pool_r6_rg.json", "w"))
    json.dump([], open(f"{G_DIR}/box/kept.json", "w"))
    np.save(f"{OUT}/S_va.npy", probit_rank(bva)); np.save(f"{OUT}/S_ev.npy", probit_rank(bev))
    print("EXPORT_OK")

elif cmd == "cands":
    P = np.load(f"{G_DIR}/adx/pool_rg/pool_r6_rg.npz", allow_pickle=False)
    y = P["y_va"].astype(int); vri = P["va_rowidx"]
    assert np.array_equal(np.load(f"{A2}/va_rowidx.npy"), vri)
    assert np.array_equal(np.load(f"{A2}/ev_rowid.npy").astype(str), P["ev_rowid"].astype(str))
    S = {m: np.load(f"{OUT}/S_{m}.npy") for m in ("va", "ev")}
    R = {m: np.load(f"{A2}/a1terms_{m}.npy") for m in ("va", "ev")}
    J = {m: np.load(f"{A2}/j14cen_{m}.npy") for m in ("va", "ev")}
    os.makedirs(C_DIR, exist_ok=True); np.save(f"{C_DIR}/rows_va.npy", vri)
    grid = np.round(np.arange(0, 0.2001, 0.005), 3)
    aucs = [roc_auc_score(y, S["va"] + R["va"] + g * J["va"]) for g in grid]
    g_star = float(grid[int(np.argmax(aucs))])
    print(f"S {roc_auc_score(y, S['va']):.5f}  S+R {roc_auc_score(y, S['va'] + R['va']):.5f}  "
          f"S+R+0.105J {roc_auc_score(y, S['va'] + R['va'] + 0.105 * J['va']):.5f}  in-sample g* {g_star} -> {max(aucs):.5f}")
    cands = {"fm2_S": lambda m: S[m], "fm2_a1r7": lambda m: S[m] + R[m], "fm2_j14": lambda m: J[m],
             "fm2_a2_g105": lambda m: S[m] + R[m] + 0.105 * J[m], "fm2_a2_gstar": lambda m: S[m] + R[m] + g_star * J[m]}
    for n, f in cands.items():
        np.save(f"{C_DIR}/{n}_va.npy", f("va")); np.save(f"{C_DIR}/{n}_ev.npy", f("ev"))
    json.dump({"g_star": g_star, "grid_auc": dict(zip(map(str, grid), map(float, aucs)))}, open(f"{C_DIR}/g_scan.json", "w"))
    # (c) honest residual over S+R on the house folds (box/gate.py's event hash), g for J (and for a noise column) picked on
    # 3 folds by AUC, read on the 4th
    ev_of = np.load("data/train.npz")["r_ev"][vri]
    fold = (ev_of.astype(np.int64) * np.int64(2654435761) % 2**32) % 4
    base = S["va"] + R["va"]; noise = np.random.default_rng(0).standard_normal(len(y))
    for nm, col in (("J", J["va"]), ("noise", noise)):
        d = []
        for k in range(4):
            tr, te = fold != k, fold == k
            gk = max(grid, key=lambda g: roc_auc_score(y[tr], base[tr] + g * col[tr]))
            d.append((roc_auc_score(y[te], base[te] + gk * col[te]) - roc_auc_score(y[te], base[te]), gk))
        dd = np.array([x[0] for x in d])
        print(f"(c) honest residual {nm} over S+R: mean {dd.mean():+.5f} folds {np.round(dd, 5).tolist()} "
              f"({int((dd > 0).sum())}/4), g per fold {[x[1] for x in d]}")
    print("CANDS_OK")
