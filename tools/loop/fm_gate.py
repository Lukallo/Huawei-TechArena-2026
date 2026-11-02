"""loop-feinmaster gate (copy of mg_gate.py on loop-magpie): paired held-out team greedy of the r6_rg pool (board 0.830878) vs the pool + candidate families.

Same folds and Caruana as Adarsh's r6_team_greedy.py (2 repeats x 2 event halves, rng seed 0, 48 steps), so our deltas
compare directly with his. The pool comes from his export (agent-exchange 2026-11-01, r7_export_pool.py), already aligned.

  python tools/loop/fm_gate.py NAME:VA.npy:RVA.npy[:EV.npy] [NAME2:...]  [--csv OUT.csv]
    VA.npy  validation scores (any VAL_DAY=4 row order); RVA.npy the train-row index of each of those rows
            (e.g. data/s4_Rva.npy). Rows are aligned to the pool by train-row index; every pool row must be covered.
    EV.npy  eval scores in eval.npz row order (data/final_Rev / r_rowid order, as pipeline.py final writes them).
  Env: POOL_W (json with "weights": base families of POOL, default the 10 r6_rg families), POOL (default $FM_POOL_DIR/pool_r6_rg.npz, FM_POOL_DIR default: fm_pool/ next to the repo folder), FAST=1 (24 Caruana steps instead of 48).
Prints, per candidate: standalone AUC, within-event Spearman vs the r6_rg blend and vs rglgb, and the line
  cand vs base +0.000xx folds [...] (k/4 > 0)     <- tools/loop/passed.py parses this
With --csv: full-val Caruana on pool + candidates, writes the eval CSV (rank-normalised, strictly inside (0,1)).
"""
import os, sys
import numpy as np
from scipy.stats import rankdata
from sklearn.metrics import roc_auc_score

POOL = os.environ.get("POOL") or os.path.join(os.environ.get("FM_POOL_DIR") or os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "..", "fm_pool"), "pool_r6_rg.npz")
D = os.environ.get("DATA_DIR", "data")
STEPS = 24 if os.environ.get("FAST") == "1" else 48
args = [a for a in sys.argv[1:] if not a.startswith("--")]
OUT = sys.argv[sys.argv.index("--csv") + 1] if "--csv" in sys.argv else None
if OUT in args:
    args.remove(OUT)

z = np.load(POOL, allow_pickle=False)
y = z["y_va"].astype(np.int8); ri = z["va_rowidx"]; ev_rid = z["ev_rowid"]
W0 = {'tsfx24g': 1, 'mnlx_lsf_k24_seed0': 4, 'mnlx_tsf_k16_seed0': 5, 'mnlx_tsf_k20_seed0': 3, 'mnlx_warm_k12_seed0': 2,
      'tsfxw14g': 1, 'tsfx20g': 2, 'tsfx16g': 8, 'lsfx24g': 6, 'rglgb': 16}
if os.environ.get("POOL_W"):  # e.g. pool_box_auto_2.json: base families + fixed weights of another exported pool
    import json; W0 = json.load(open(os.environ["POOL_W"]))["weights"]
rk = lambda v: rankdata(v) / len(v)
names = list(W0)
REF = next((n for n in ('rglgb', 'rgxe') if n in names), names[-1])  # Spearman reference family (refit sets swap rglgb for rgxe)
Xva = [rk(z[f"va_{n}"]) for n in names]; Xev = [rk(z[f"ev_{n}"]) for n in names]
pool_va = rk(sum(W0[n] * x for n, x in zip(names, Xva)))

our_rid = np.load(f"{D}/eval.npz", allow_pickle=True)["r_rowid"].astype(str)
pos_ev = {r: i for i, r in enumerate(our_rid.tolist())}
ev_idx = np.array([pos_ev[r] for r in ev_rid.tolist()])


def within_spearman(a, b):
    A = rankdata(a.reshape(-1, 10), axis=1); B = rankdata(b.reshape(-1, 10), axis=1)
    A -= A.mean(1, keepdims=True); B -= B.mean(1, keepdims=True)
    den = np.sqrt((A * A).sum(1) * (B * B).sum(1)); ok = den > 0
    return float(((A * B).sum(1)[ok] / den[ok]).mean())


new = []
for a in args:
    # tolerate Windows drive letters: split on ':' that are followed by a path, rejoin "C" + ":/..."
    toks, cur = [], ""
    for t in a.split(":"):
        if len(t) == 1 and t.isalpha():
            cur = t + ":"; continue
        toks.append(cur + t); cur = ""
    nm, va_f, rva_f = toks[:3]; ev_f = toks[3] if len(toks) > 3 else None
    va = np.load(va_f).astype(np.float64).ravel(); rva = np.load(rva_f).ravel()
    assert len(va) == len(rva), f"{nm}: {len(va)} scores vs {len(rva)} rows"
    pos = {r: i for i, r in enumerate(rva.tolist())}
    miss = [r for r in ri[:1000].tolist() if r not in pos]
    assert not miss, f"{nm}: pool rows missing from {rva_f}"
    v = va[np.array([pos[r] for r in ri.tolist()])]
    assert np.isfinite(v).all(), f"{nm}: non-finite val scores"
    e = None
    if ev_f:
        e = np.load(ev_f).astype(np.float64).ravel(); assert len(e) == 529390 and np.isfinite(e).all(); e = e[ev_idx]
    print(f"{nm:24s} standalone val {roc_auc_score(y, v):.5f} | within-event Spearman vs r6_rg blend "
          f"{within_spearman(v, pool_va):.4f}, vs {REF} {within_spearman(v, Xva[names.index(REF)]):.4f}", flush=True)
    names.append(nm); Xva.append(rk(v)); Xev.append(rk(e) if e is not None else None); new.append(nm)

print(f"pool r6_rg full-val (fixed weights) {roc_auc_score(y, pool_va):.5f}  (Adarsh: 0.81747)", flush=True)
Xva = np.column_stack(Xva); isnew = np.array([n in new for n in names])


def caruana(X, yy, steps=STEPS):
    cnt = np.zeros(X.shape[1]); cur = np.zeros(len(X))
    for t in range(steps):
        best = max(range(X.shape[1]), key=lambda j: roc_auc_score(yy, (cur * t + X[:, j]) / (t + 1)))
        cnt[best] += 1; cur = (cur * t + X[:, best]) / (t + 1)
    return cnt


if new:
    nE = len(y) // 10; rng = np.random.default_rng(0); res = {"cand": [], "base": []}
    for rep in range(2):
        half = np.repeat(rng.random(nE) < 0.5, 10)
        for tr in (half, ~half):
            te = ~tr
            for k, cols in (("cand", np.ones(len(names), bool)), ("base", ~isnew)):
                w = caruana(Xva[tr][:, cols], y[tr])
                res[k].append(roc_auc_score(y[te], Xva[te][:, cols] @ w / w.sum()))
            print(f"  fold done: cand {res['cand'][-1]:.5f} base {res['base'][-1]:.5f}", flush=True)
    for k, v in res.items():
        print(f"held-out greedy, {k}: {np.mean(v):.5f}  (folds {np.round(v, 5)})")
    d = np.array(res["cand"]) - np.array(res["base"])
    print(f"cand vs base {d.mean():+.5f} folds {np.round(d, 5)} ({(d > 0).sum()}/4 > 0)", flush=True)

if OUT:
    w = caruana(Xva, y)
    print("weights:", {n: int(c) for n, c in zip(names, w) if c}, f"| full-val {roc_auc_score(y, Xva @ w / w.sum()):.5f}")
    cols = [j for j in range(len(names)) if w[j]]
    assert all(Xev[j] is not None for j in cols), "a picked family has no eval scores"
    p = rankdata(sum(w[j] * Xev[j] for j in cols)) / (len(ev_rid) + 1)
    assert len(p) == 529390 and np.isfinite(p).all() and (p > 0).all() and (p < 1).all()
    with open(OUT, "w", encoding="utf-8", newline="") as f:
        f.write("rowid,predicted_probability\n"); f.writelines(f"{r},{v:.6g}\n" for r, v in zip(ev_rid, p))
    print(f"wrote {OUT}")
